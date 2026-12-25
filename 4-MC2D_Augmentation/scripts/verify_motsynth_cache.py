"""Check MOTSynth time alignment against EXP-002 without expanding its training PNGs."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from hashlib import sha256
import time

import cv2
import numpy as np

from prepare_motsynth_cache import CACHE, COUNT, ROOT, FRAMES, png_digest, partition, read, check, digest
from common.bayer import rggb
from prepare_motsynth_full import check_images


def validate(job):
    video, split, record_sha, input_sha, wait = job
    cv2.setNumThreads(1)
    record = ROOT / ".records" / (video + ".json")
    saved = ROOT / ".input_records" / (video + ".json")
    check(digest(record) == record_sha and digest(saved) == input_sha, f"Record changed: {video}")
    data = read(record)
    check([i["frame_n"] for i in data["images"]] == list(FRAMES), f"Targets changed: {video}")
    hashes = dict(read(saved)["hashes"], rgb=data["meta"]["png"])
    if split != "train":
        for fmt, expected in hashes.items():
            check_images(ROOT, video, split, fmt, expected)
        return split
    marker = CACHE / (video + ".json")
    deadline = time.monotonic() + wait
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(1)
    path = marker.with_suffix(".rgb")
    info = read(marker)
    check(info["frames"] == COUNT and info["record"] == record_sha, f"Wrong metadata: {video}")
    check(path.stat().st_size == COUNT * 384 * 672 * 3, f"Wrong size: {video}")
    clips = np.memmap(path, dtype=np.uint8, mode="r", shape=(len(FRAMES), 3, 384, 672, 3))
    h = sha256()
    for j, clip in enumerate(clips):
        h.update(clip)
        bayer = cv2.merge([rggb(frame) for frame in clip])
        check(png_digest(clip[-1]) == hashes["rgb"][j], f"RGB mismatch: {video}/{FRAMES[j]}")
        check(png_digest(bayer) == hashes["bayer3"][j], f"Bayer3 mismatch: {video}/{FRAMES[j]}")
    check(h.hexdigest() == info["sha256"], f"Cache hash mismatch: {video}")
    return split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", type=int, default=0, help="Seconds to wait for each in-progress video")
    args = p.parse_args()
    groups = partition()
    manifest = read(ROOT / "bayer3/manifest.json")
    for split, sha in manifest["coco_sha256"].items():
        check(digest(ROOT / "annotations" / f"instances_{split}.json") == sha, split)
    saved = {row["video"]: row["record"] for row in manifest["videos"]}
    jobs = [(v, groups[v], saved[v], manifest["input_records"][v], args.wait) for v in sorted(groups)]
    counts = dict(train=0, val=0, test=0)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, split in enumerate(pool.map(validate, jobs), 1):
            counts[split] += len(FRAMES)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", counts, flush=True)
    check(counts == dict(train=55080, val=6840, test=6840), "Incomplete verification")


if __name__ == "__main__":
    main()
