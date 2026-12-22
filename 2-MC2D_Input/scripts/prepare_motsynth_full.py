"""Prepare and verify all four MOTSynth inputs at 672x384 from one video decode."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import errno
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np

from runs import ROOT, DATA, FORMATS, check, digest, lock, read, atomic, save_json
from input_data import coco_chunks, images_at_t, rggb

SOURCE = Path.home() / "datasets/MC2D/dataset/MOTSynth"
SPLIT = ROOT / "metadata/motsynth_full/split.json"
BASE = DATA / "motsynth_full/672x384/stride20"
SIZE = (672, 384)
FRAMES = range(3, 1801, 20)  # frame_n is 1-based, keep two past frames available
CATEGORIES = [dict(id=1, name="person")]
VERSION = 1


def partition():
    groups = read(SPLIT)
    videos = {v: part for part, names in groups.items() for v in names}
    check([len(groups[p]) for p in ("train", "val", "test")] == [612, 76, 76], "Split size")
    check(set(videos) == {f"{i:03d}" for i in range(768) if i not in (524, 629, 652, 757)},
          "Unexpected video set")
    check(all(part == videos[f"{int(v)^128:03d}"] for v, part in videos.items()), "Day/night leakage")
    return videos


def resize(bgr):
    check(bgr.shape == (1080, 1920, 3), "Invalid source dimensions")
    frame = cv2.resize(bgr, (672, 378), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(frame, 3, 3, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def labels(blob, video):
    data = json.loads(blob)
    check(str(data["info"]["seq_name"]).zfill(3) == video, "Sequence ID mismatch")
    ids = {im["id"]: im["frame_n"] for im in data["images"]}
    check(sorted(ids.values()) == list(range(1,1801)), "Invalid frame_n")
    boxes = defaultdict(list)
    for a in data["annotations"]:
        n = ids[a["image_id"]]
        if n not in FRAMES or a["category_id"] != 1:
            continue
        x, y, w, h = a["bbox"]
        x2, y2 = min(1920, x+w), min(1080, y+h)
        x, y = max(x, 0), max(y, 0)
        if x2 <= x or y2 <= y:
            continue
        bw, bh = (x2-x)*.35, (y2-y)*.35
        boxes[n].append(dict(image_id=int(video)*1000000+n, category_id=1, track_id=a["ped_id"],
                             bbox=[x*.35, y*.35+3, bw, bh], area=bw*bh, iscrowd=int(a["iscrowd"])))
    return [b for n in FRAMES for b in boxes[n]]


def copy_exact(fd, size, dest, name):
    # WSL's 9p transport can fail a large read with ENOMEM even with free RAM.
    # Positional I/O allows a short or failed read to resume at the first missing byte.
    sha = hashlib.sha256()
    offset = failures = 0
    chunk = 4 * 1024 * 1024
    while offset < size:
        try:
            block = os.pread(fd, min(chunk, size - offset), offset)
        except OSError as exc:
            if exc.errno != errno.ENOMEM or failures >= 8:
                raise
            chunk = max(4096, min(chunk // 2, 24 * 1024))
            failures += 1
            print(f"RETRY {name} offset={offset} chunk={chunk} attempt={failures}", flush=True)
            time.sleep(min(.25 * 2**(failures-1), 4.))
            continue
        if not block:
            raise EOFError(f"Short source: {name} at {offset} of {size}")
        check(dest.write(block) == len(block), f"Short write: {name}")
        sha.update(block)
        offset += len(block)
        failures = 0
    dest.flush()
    return sha.hexdigest()


def copy_source(path, out, dest=None):
    # Sequential reads avoid competing seeks on an external disk.
    target = io.BytesIO() if dest is None else dest
    with (out/".io.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with path.open("rb", buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            sha = copy_exact(f.fileno(), size, target, path.name)
    return sha, target.getvalue() if dest is None else None


def source_paths(source, video):
    return (source / "video" / f"div{int(video)//256+1}" / (video + ".mp4"),
            source / "MOTSynth_coco_annotations/annotations" / (video + ".json"))


def stamps(files):
    return [[st.st_size, st.st_mtime_ns] for st in map(Path.stat, files)]


@contextmanager
def movie_file(movie, out):
    # Avoid staging hundreds of GB of WSL-local videos through temporary files.
    if not movie.resolve().is_relative_to("/mnt"):
        yield str(movie), digest(movie)
        return
    with NamedTemporaryFile(suffix=".mp4", dir=out) as tmp:
        sha, _ = copy_source(movie, out, tmp)
        yield tmp.name, sha


def annotations(ann, out, video):
    # One large COCO JSON can expand to several times its on-disk size.
    with (out / ".labels.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if ann.resolve().is_relative_to("/mnt"):
            sha, blob = copy_source(ann, out)
        else:
            blob = ann.read_bytes()
            sha = hashlib.sha256(blob).hexdigest()
        return sha, labels(blob, video)


def write_png(path, image):
    if path.exists():
        check(np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), image),
              f"Existing PNG differs: {path}")
        return digest(path)
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    check(ok, str(path))
    with atomic(path, binary=True) as f:
        f.write(png)
    return hashlib.sha256(png).hexdigest()


def decode(movie, out, video, split, rgb_only, expected_sha=None):
    modes = ("rgb",) if rgb_only else FORMATS
    folders = {fmt: out / fmt / "images" / split / video for fmt in modes}
    hashes = {fmt: [] for fmt in modes}
    photos = []
    with movie_file(movie, out) as (name, movie_hash):
        check(expected_sha is None or movie_hash == expected_sha, f"Changed MP4: {video}")
        cap = cv2.VideoCapture(name, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            check(cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1800, str(movie))
            needed = FRAMES if rgb_only else {t - lag for t in FRAMES for lag in range(3)}
            history = []
            for n in range(1, 1801):
                check(cap.grab(), f"Decode {movie} frame {n}")
                if n not in needed:
                    continue
                ok, bgr = cap.retrieve()
                check(ok, f"Read {movie} frame {n}")
                rgb = cv2.cvtColor(resize(bgr), cv2.COLOR_BGR2RGB)
                if not rgb_only:
                    history.append(rggb(rgb))
                if n not in FRAMES:
                    continue
                check(rgb_only or len(history) == 3, f"Missing history: {video}/{n}")
                filename = f"{n:06d}.png"
                for fmt, arr in images_at_t(rgb, history, modes):
                    path = folders[fmt] / filename
                    hashes[fmt].append(write_png(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)))
                history.clear()
                photos.append(dict(id=int(video)*1000000+n, width=672, height=384, video=video,
                                   frame_n=n, t=n-1, file_name=f"{split}/{video}/{filename}"))
        finally:
            cap.release()
    return movie_hash, photos, hashes


def check_images(out, video, split, fmt, hashes):
    check(len(hashes) == len(FRAMES), f"Bad {fmt} count: {video}")
    for n, sha in zip(FRAMES, hashes):
        path = out / fmt / "images" / split / video / f"{n:06d}.png"
        check(digest(path) == sha, f"PNG checksum mismatch: {path}")


def video_item(out, video, split):
    return dict(video=video, split=split, samples=len(FRAMES),
                record=digest(out / ".records" / (video + ".json")))


def convert(source, out, video, split, verify, rgb_only=False):
    cv2.setNumThreads(1)
    movie, ann = source_paths(source, video)
    stamp = stamps((movie, ann))
    record = out / ".records" / (video + ".json")
    marker = out / ".input_records" / (video + ".json")
    if record.is_file():
        meta = read(record)["meta"]
        check(meta["source"] == stamp and meta["version"] == VERSION and meta["split"] == split
              and meta["video"] == video and meta["samples"] == len(FRAMES),
              f"Source or conversion changed for {video}")
        check_images(out, video, split, "rgb", meta["png"])
        if rgb_only:
            return meta
        if marker.is_file():
            saved = read(marker)
            check(saved["rgb"] == video_item(out, video, split), f"Changed RGB record: {video}")
            for fmt in FORMATS[1:]:
                check_images(out, video, split, fmt, saved["hashes"][fmt])
            return meta
        check(not verify, f"Missing {marker}")
        # Upgrade an existing RGB-only conversion after comparing every RGB pixel.
        _, _, hashes = decode(movie, out, video, split, False, meta["video_sha256"])
        check(hashes.pop("rgb") == meta["png"] and stamps((movie, ann)) == stamp,
              f"Changed RGB source: {video}")
    else:
        check(not verify and not marker.exists(), f"Missing {record}")
        movie_hash, photos, hashes = decode(movie, out, video, split, rgb_only)
        ann_hash, objects = annotations(ann, out, video)
        check(stamps((movie, ann)) == stamp, f"Source changed during conversion: {video}")
        meta = dict(video=video, split=split, samples=len(photos), version=VERSION, source=stamp,
                    png=hashes.pop("rgb"), video_sha256=movie_hash, label_sha256=ann_hash,
                    boxes=sum(not o["iscrowd"] for o in objects), crowd=sum(o["iscrowd"] for o in objects))
        with atomic(record) as f:
            json.dump(dict(meta=meta, images=photos, annotations=objects), f, separators=(",",":"), allow_nan=False)
    if not rgb_only:
        save_json(marker, dict(rgb=video_item(out, video, split), hashes=hashes))
    return meta


def publish(path, data, verify):
    if not verify and not path.exists():
        save_json(path, data)
    check(read(path) == data, f"Metadata mismatch: {path}")


def finish(out, videos, metas, verify, rgb_only=False):
    recipe = dict(dataset="motsynth_full", size="672x384", dt=1, stride=20, sample=None,
                  first_frame_n=3, classes=CATEGORIES, split_sha256=digest(SPLIT),
                  geometry="672x378+3+3", version=VERSION)
    coco = {}
    for part in ("train", "val", "test"):
        paths = [out/".records"/(v+".json") for v in sorted(videos) if videos[v]==part]
        path = out/"annotations"/f"instances_{part}.json"
        chunks = coco_chunks(paths, CATEGORIES)
        if verify or path.exists():
            sha = hashlib.sha256()
            for chunk in chunks:
                sha.update(chunk)
            check(digest(path) == sha.hexdigest(), str(path))
        else:
            with atomic(path, binary=True) as f:
                for chunk in chunks:
                    f.write(chunk)
        coco[part] = digest(path)
        print(part, len(paths)*len(FRAMES), "images", sum(metas[p.stem]["boxes"] for p in paths), "boxes", flush=True)
    recipe_path = out/"recipe.json"
    publish(recipe_path, recipe, verify)
    manifest = dict(recipe=digest(recipe_path), format="rgb", coco_sha256=coco,
                    videos=[video_item(out, v, videos[v]) for v in sorted(videos)])
    publish(out / "rgb/manifest.json", manifest, verify)
    if not rgb_only:
        records = {v: digest(out / ".input_records" / (v + ".json")) for v in sorted(videos)}
        for fmt in FORMATS[1:]:
            publish(out / fmt / "manifest.json", dict(manifest, format=fmt, input_records=records), verify)
    print("Verified" if verify else "Prepared", out, "rgb" if rgb_only else " ".join(FORMATS), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=BASE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rgb-only", action="store_true", help="Only generate/check RGB and COCO")
    p.add_argument("--verify", action="store_true", help="Check source stats, PNG hashes, COCO and manifests without decoding")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    args.source = args.source.expanduser().resolve()
    start = time.monotonic()
    out = args.output.expanduser().resolve()
    videos = partition()
    missing = [path for v in videos for path in source_paths(args.source, v)
               if not path.is_file() or not path.stat().st_size]
    if missing:
        p.error(f"{len(missing)} missing or empty source files, first: {missing[0]} (check --source)")
    if args.verify and not out.is_dir():
        p.error(f"Missing output: {out}")
    print(f"{args.source} -> {out} ({args.workers} workers)", flush=True)
    order = sorted(videos, key=lambda v: (int(v)//256, int(v)%128, int(v)))
    with lock(out/".prepare.lock"), ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(convert, args.source, out, v, videos[v], args.verify, args.rgb_only): v for v in order}
        metas = {}
        for job in as_completed(jobs):
            v = jobs[job]
            try:
                metas[v] = job.result()
                print(f"[{len(metas)}/764] {v} {time.monotonic()-start:.1f}s", flush=True)
            except Exception as e:
                print(f"ERROR {v} {e!r}", flush=True)
        check(len(metas)==764, "Incomplete conversion. Re-run to retry incomplete videos.")
        finish(out, videos, metas, args.verify, args.rgb_only)


if __name__ == "__main__":
    main()
