"""Add Gray1, Bayer1 and Bayer3 alongside a completed 672x384 RGB dataset."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from input_data import images_at_t, rggb
import prepare_motsynth_full as mot
import prepare_ua_detrac_full as detrac
from runs import DATA, FORMATS, FULL_DATASETS, Run, atomic, check, digest, inputs, lock, read, save_json

MODES = tuple(fmt for fmt in FORMATS if fmt != "rgb")


def frames(dataset, source, base, video, targets, record):
    """Return consecutive triplets at each target, never treating stride as delta t."""
    if dataset == "ua_detrac_full":
        seq = SimpleNamespace(movie=source / "DETRAC-Images.zip", name=video)
        history = deque(maxlen=3)
        for n in range(1, targets[-1] + 1):
            history.append(detrac.resize(detrac.ua.read_frame(seq, n)))
            if n in targets:
                yield n, tuple(history)
        return

    movie = source / "video" / f"div{int(video)//256+1}" / (video + ".mp4")
    with mot.movie_file(movie, base) as (name, sha):
        check(sha == record["meta"]["video_sha256"], f"Changed MP4: {video}")
        cap = cv2.VideoCapture(name, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            check(cap.isOpened(), str(movie))
            n = 0
            for t in targets:
                while n < t - 3:
                    check(cap.grab(), f"Decode {video} frame {n+1}")
                    n += 1
                triplet = []
                for _ in range(3):
                    ok, frame = cap.read()
                    check(ok, f"Decode {video} frame {n+1}")
                    triplet.append(mot.resize(frame))
                    n += 1
                yield n, triplet
        finally:
            cap.release()


def convert(job):
    dataset, source, base, item, verify = job
    cv2.setNumThreads(1)
    video, part = item["video"], item["split"]
    record = base / ".records" / (video + ".json")
    check(digest(record) == item["record"], f"Changed RGB record: {video}")
    targets = range(3, 3 + FULL_DATASETS[dataset] * item["samples"], FULL_DATASETS[dataset])
    marker = base / ".input_records" / (video + ".json")
    if marker.is_file() and not verify:
        saved = read(marker)
        check(saved["rgb"] == item, f"Changed RGB data: {video}")
        for fmt in MODES:
            for t, sha in zip(targets, saved["hashes"][fmt], strict=True):
                path = base / fmt / "images" / part / video / f"{t:06d}.png"
                check(digest(path) == sha, str(path))
        return digest(marker)

    hashes = {fmt: [] for fmt in MODES}
    stream = frames(dataset, source, base, video, targets, read(record))
    for expected, (t, bgr) in zip(targets, stream, strict=True):
        check(t == expected and len(bgr) == 3, f"Bad triplet: {video}/{t}")
        rel = Path("images") / part / video / f"{t:06d}.png"
        reference = cv2.imread(str(base / "rgb" / rel), cv2.IMREAD_UNCHANGED)
        check(np.array_equal(reference, bgr[-1]), f"RGB mismatch: {rel}")
        rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in bgr]
        for fmt, arr in images_at_t(rgb[-1], [rggb(img) for img in rgb], MODES):
            path = base / fmt / rel
            image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if verify or path.exists():
                check(np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), image), str(path))
            else:
                ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                check(ok, str(path))
                with atomic(path, binary=True) as f:
                    f.write(png)
            hashes[fmt].append(digest(path))
    detrac.publish(marker, dict(rgb=item, hashes=hashes), verify)
    return digest(marker)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=FULL_DATASETS, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true", help="Recompute every triplet from source")
    args = p.parse_args()
    run = Run(args.dataset, "yolo26n", "rgb", 0, "672x384")
    base = run.folder(args.data_root)
    source = args.source or (detrac.SOURCE if args.dataset == "ua_detrac_full" else mot.SOURCE)
    with lock(base / ".prepare.lock"):
        ref, _ = inputs(run, args.data_root)
        if args.dataset == "ua_detrac_full":
            name = "DETRAC-Images.zip"
            check(digest(source / name) == read(base / "recipe.json")["sources"][name], name)
        for part, sha in ref["coco_sha256"].items():
            path = base / "annotations" / f"instances_{part}.json"
            check(digest(path) == sha, str(path))
        jobs = [(args.dataset, source, base, v, args.verify) for v in ref["videos"]]
        records = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, sha in enumerate(pool.map(convert, jobs), 1):
                video = ref["videos"][i-1]["video"]
                records[video] = sha
                print(f"[{i}/{len(jobs)}] {video}", flush=True)
        for fmt in MODES:
            path = base / fmt / "manifest.json"
            manifest = dict(ref, format=fmt, input_records=records)
            detrac.publish(path, manifest, args.verify or path.exists())
        print("Verified" if args.verify else "Prepared", base, *MODES)


if __name__ == "__main__":
    main()
