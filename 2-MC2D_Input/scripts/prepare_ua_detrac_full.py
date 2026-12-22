"""UA-DETRAC full RGB, 672x384 letterbox, one target every two frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat

from datasets import ua_detrac as ua
from input_data import coco_chunks, detection_labels
from runs import DATA, ROOT, atomic, check, digest, lock, read, save_json

META = ROOT / "metadata/ua_detrac_full"
SOURCE = Path.home() / "datasets/MC2D/dataset/UA-DETRAC"
BASE = DATA / "ua_detrac_full/672x384/stride2"
PARTS = ("train", "val", "test")


def frames(count):
    return range(3, count + 1, 2)


def partition():
    groups, lengths = read(META / "split.json"), read(META / "frames.json")
    check(set(groups) == set(PARTS) and [len(groups[p]) for p in PARTS] == [50, 10, 40],
          "Wrong split counts")
    videos = {v: p for p in PARTS for v in groups[p]}
    check(len(videos) == 100 and set(videos) == set(lengths) and
          all(groups[p] == sorted(groups[p]) for p in PARTS), "Wrong video IDs or order")
    return videos, lengths


def resize(image):
    check(image.shape == (540, 960, 3), "Expected 960x540 JPEG")
    scaled = cv2.resize(image, (672, 378), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(scaled, 3, 3, 0, 0, cv2.BORDER_CONSTANT, value=(114,)*3)


def labels(source, video, part, count):
    official = "Test" if part == "test" else "Train"

    def blob(ext):
        path = source / f"DETRAC-{official}-Annotations-{ext.upper()}.zip"
        with ZipFile(path) as archive:
            return archive.read(f"{path.stem}/{video}.{ext}")

    xml = ET.fromstring(blob("xml"))
    mat = loadmat(BytesIO(blob("mat")), struct_as_record=False)["gtInfo"].item()
    gt = {k: getattr(mat, k) for k in ("X", "Y", "W", "H", "frameNums")}
    # The XML box of track 27 jumps to track 28 at frames 320..324.
    # Retain MAT geometry. Require unambiguous
    # XML matches for the same MAT column at both ends of the discrepancy.
    repair = video == "MVI_20064"
    if repair:
        col = 25
        def box(n):
            x, y, w, h = (float(gt[k][n-1, col]) for k in "XYWH")
            return (x-w/2-1, y-h-1, w, h)
        before, after = box(319), box(325)
        corrected = {n: box(n) for n in range(320, 325)}
        check(corrected[323] == (915, 62, 45, 27), "Unexpected MVI_20064 geometry")
        for key in ("W", "H"):
            gt[key][319:324, col] = 0
    seq = SimpleNamespace(name=video, frames=count, positives=int(np.count_nonzero(gt["W"][2:])))
    boxes = ua.match_targets(seq, xml, gt)
    if repair:
        check(all((1, 27, 0, b) in boxes[n] for n, b in ((319, before), (325, after)))
              and all(t != 27 for n in corrected for _, t, _, _ in boxes[n]), "Unverified track 27")
        for n, target in corrected.items():
            boxes[n].append((1, 27, 0, target))
    return {n: boxes[n] for n in frames(count)}


def publish(path, obj, verify):
    if not verify:
        save_json(path, obj)
    check(read(path) == obj, f"Metadata mismatch: {path}")


def convert(job):
    source, out, video, part, count, verify = job
    cv2.setNumThreads(1)
    seq = SimpleNamespace(movie=source / "DETRAC-Images.zip", name=video)
    boxes = labels(source, video, part, count)
    folder = out / "rgb/images" / part / video
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    images, annotations, hashes = [], [], []
    for n in frames(count):
        path = folder / f"{n:06d}.png"
        image = resize(ua.read_frame(seq, n))
        if verify:
            check(np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), image), str(path))
        else:
            ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            check(ok, str(path))
            with atomic(path, binary=True) as f:
                f.write(buf)
        hashes.append(digest(path))
        image_id = int(video[4:]) * 10000 + n
        images.append(dict(id=image_id, width=672, height=384, video=video, frame_n=n, t=n-1,
                           file_name=f"{part}/{video}/{path.name}"))
        _, objects = detection_labels(boxes[n], 960, 540, (.7, .7), (0, 3), 672, image_id)
        annotations.extend(objects)
    check({p.name for p in folder.iterdir()} == {f"{n:06d}.png" for n in frames(count)},
          f"Unexpected frames in {folder}")
    record = out / ".records" / (video + ".json")
    publish(record, dict(images=images, annotations=annotations, png=hashes), verify)
    return dict(video=video, split=part, samples=len(images), record=digest(record),
                boxes=sum(not a["iscrowd"] for a in annotations))


def prepare(args):
    out = args.output
    videos, lengths = partition()
    source_hashes = {}
    for line in (ua.META / "checksums.sha256").read_text().splitlines():
        sha, name = line.split()
        check(digest(args.source / name) == sha, f"Source checksum mismatch: {name}")
        source_hashes[name] = sha
    recipe = dict(dataset="ua_detrac_full", size="672x384", stride=2, dt=1, sample=None,
                  first_frame_n=3, geometry="672x378+3+3", classes=ua.categories(), version=1,
                  split_sha256=digest(META / "split.json"), frames_sha256=digest(META / "frames.json"),
                  sources=source_hashes)
    recipe_path = out / "recipe.json"
    if not recipe_path.exists():
        check(not args.verify and all(p.name == ".prepare.lock" for p in out.iterdir()),
              "Missing recipe or unrelated output folder")
        save_json(recipe_path, recipe)
    check(read(recipe_path) == recipe, f"Wrong recipe: {out}")
    jobs = [(args.source, out, v, part, lengths[v], args.verify) for v, part in videos.items()]
    metas = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for meta in pool.map(convert, jobs):
            metas.append(meta)
            print(f"[{len(metas)}/100] {meta['video']} {meta['samples']}", flush=True)
    coco = {}
    for part in PARTS:
        selected = [m for m in metas if m["split"] == part]
        ids = {m["video"] for m in selected}
        check({p.name for p in (out/"rgb/images"/part).iterdir()} == ids, part)
        paths = [out / ".records" / (m["video"] + ".json") for m in selected]
        path = out / "annotations" / f"instances_{part}.json"
        chunks = coco_chunks(paths, ua.categories())
        if args.verify:
            sha = sha256()
            for chunk in chunks:
                sha.update(chunk)
            check(sha.hexdigest() == digest(path), str(path))
        else:
            with atomic(path, binary=True) as f:
                for chunk in chunks:
                    f.write(chunk)
        coco[part] = digest(path)
        print(part, len(paths), "videos", sum(m["samples"] for m in selected), "images",
              sum(m["boxes"] for m in selected), "boxes")
    manifest = dict(recipe=digest(recipe_path), format="rgb", coco_sha256=coco, videos=metas)
    publish(out / "rgb/manifest.json", manifest, args.verify)
    print("Verified" if args.verify else "Prepared", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with lock(args.output / ".prepare.lock"):
        prepare(args)
