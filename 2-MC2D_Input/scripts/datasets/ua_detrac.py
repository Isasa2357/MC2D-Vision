"""Pinned UA-DETRAC subset. Use the official MAT selection and XML class/track IDs."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

from .sources import ROOT, SPLITS, load, require, sha256

META = ROOT / "metadata/ua_detrac"
NAMES = ("car", "bus", "van", "others")
WIDTH, HEIGHT = 960, 540


@dataclass(frozen=True)
class Sequence:
    name: str
    split: str
    movie: Path
    xml: Path
    mat: Path
    movie_hash: str
    labels_hash: str
    frames: int
    positives: int


def categories():
    return [dict(id=i, name=name) for i, name in enumerate(NAMES, 1)]


def selection(source):
    split = load(META / "split.json")
    with (META / "sequences.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = [(part, name) for part in SPLITS for name in split[part]]
    require(set(split) == set(SPLITS) and len({n for _, n in ids}) == len(ids)
            and [(r["part"], r["sequence"]) for r in rows] == ids,
            "UA-DETRAC split and sequence table differ")
    hashes = {}
    for line in (META / "checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        require(sha256(source / name) == digest, f"SHA-256 mismatch: {source / name}")
        hashes[name] = digest

    # Read the 9 GB image archive only once for its checksum, before starting workers.
    archive = source / "DETRAC-Images.zip"
    selected = []
    with ZipFile(archive) as z:
        entries = Counter(z.namelist())
    for row in rows:
        name, part = row["sequence"], row["part"]
        official = "Test" if part == "test" else "Train"
        require(row["official"] == official.lower(), f"Wrong official split: {name}")
        xml, mat = [source / f"DETRAC-{official}-Annotations-{kind}.zip" for kind in ("XML", "MAT")]
        count = int(row["images"])
        require(2 < count < 1_000_000 and all(
            entries[image_path(name, i)] == 1 for i in range(1, count + 1)),
            f"Missing or duplicate frames: {name}")
        digest = hashlib.sha256((hashes[xml.name] + hashes[mat.name]).encode()).hexdigest()
        selected.append(Sequence(name, part, archive, xml, mat, hashes[archive.name],
                                 digest, count, int(row["mat_dt1_boxes"])))
    return selected


def image_path(name, frame):
    return f"DETRAC-Images/{name}/img{frame:05d}.jpg"


def read_box(node):
    box = tuple(float(node.attrib[key]) for key in ("left", "top", "width", "height"))
    require(np.isfinite(box).all() and min(box[2:]) > 0, f"Invalid UA-DETRAC box: {box}")
    return box


def match_targets(sequence, xml, gt):
    """Join by frame and rounded geometry, never by MAT column (IDs are reindexed)."""
    name, count = sequence.name, sequence.frames
    require(xml.get("name") == name, f"Wrong XML: {name}")
    require(np.array_equal(np.ravel(gt["frameNums"]), np.arange(1, count + 1)),
            f"Wrong frame numbers in MAT: {name}")
    x, y, w, h = [np.asarray(gt[k], dtype=np.float64) for k in ("X", "Y", "W", "H")]
    require(x.ndim == 2 and x.shape[0] == count and all(
        a.shape == x.shape and np.isfinite(a).all() for a in (x, y, w, h))
        and np.all((w > 0) == (h > 0)) and np.all(w >= 0) and np.all(h >= 0),
        f"Malformed gtInfo: {name}")
    frames = {}
    for node in xml.findall("frame"):
        n = int(node.attrib["num"])
        require(1 <= n <= count and n not in frames, f"Invalid XML frame: {name}/{n}")
        frames[n] = node

    # Ignore regions have no vehicle type. Represent each region once per class
    # for category-aware COCO evaluation. They never become positive YOLO labels.
    ignored = []
    for i, node in enumerate(xml.findall("ignored_region/box"), 1):
        l, t, bw, bh = read_box(node)
        ignored.extend((cat, -i, 1, (l - 1, t - 1, bw, bh))
                       for cat in range(1, len(NAMES) + 1))

    boxes = {}
    for n in range(1, count + 1):
        cols = np.flatnonzero(w[n-1] > 0)
        targets = []
        by_box = defaultdict(list)
        tracks = set()
        if n in frames:
            for obj in frames[n].findall("target_list/target"):
                key = tuple(max(1, int(v + 0.5)) for v in read_box(obj.find("box")))
                label = obj.find("attribute").attrib["vehicle_type"]
                track = int(obj.attrib["id"])
                require(track not in tracks and label in NAMES, f"Invalid target: {name}/{n}")
                tracks.add(track)
                by_box[key].append((NAMES.index(label) + 1, track))
        for j in cols:
            bw, bh = w[n-1, j], h[n-1, j]
            # MATLAB uses one-based left/top, X = center and Y = bottom.
            l, t = x[n-1, j] - bw/2, y[n-1, j] - bh
            key = (l, t, bw, bh)
            require(len(by_box[key]) == 1, f"Ambiguous or missing MAT/XML match: {name}/{n} {key}")
            category, track = by_box.pop(key)[0]
            targets.append((category, track, 0, (l - 1, t - 1, bw, bh)))
        boxes[n] = targets + ignored
    total = sum(len(v) - len(ignored) for n, v in boxes.items() if n >= 3)
    require(total == sequence.positives, f"Unexpected MAT target count: {name} {total}")
    return boxes


def annotations(seq):
    from scipy.io import loadmat

    with ZipFile(seq.xml) as z:
        xml = ET.fromstring(z.read(f"{seq.xml.stem}/{seq.name}.xml"))
    with ZipFile(seq.mat) as z:
        raw = z.read(f"{seq.mat.stem}/{seq.name}.mat")
    gt = loadmat(BytesIO(raw), squeeze_me=False, struct_as_record=False)["gtInfo"].item()
    return match_targets(seq, xml, {k: getattr(gt, k) for k in ("X", "Y", "W", "H", "frameNums")})


@lru_cache(maxsize=1)
def image_archive(path):
    # Each process has its own file handle, opened only inside the worker.
    return ZipFile(path)


def read_frame(seq, number):
    raw = image_archive(seq.movie).read(image_path(seq.name, number))
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    require(frame is not None and frame.shape == (HEIGHT, WIDTH, 3),
            f"Bad JPEG: {seq.name}/{number}")
    return frame
