"""Store three full-color frames per labeled training example, not the 20-frame gaps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import shutil
import time

import cv2
import numpy as np

from plan import MOT_DATA, FRAME, check, digest, read
from runs import atomic, lock, save_json
from prepare_motsynth_full import FRAMES, SOURCE, partition, resize, source_paths

ROOT = MOT_DATA
CACHE = ROOT / "train_rgb"
COUNT = len(FRAMES) * 3
BYTES = COUNT * FRAME


def png_digest(rgb):
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
    check(ok, "Could not encode PNG")
    return hashlib.sha256(data).hexdigest()


def convert(video, verify):
    cv2.setNumThreads(1)
    path = CACHE / (video + ".rgb")
    marker = path.with_suffix(".json")
    record = ROOT / ".records" / (video + ".json")
    saved = ROOT / ".input_records" / record.name
    movie, _ = source_paths(SOURCE, video)
    have_record = record.is_file() and saved.is_file()
    if have_record:
        meta = read(record)["meta"]
        check(meta["video"] == video and meta["split"] == "train", video)
        identity = dict(source=meta["video_sha256"], frames=COUNT, record=digest(record))
    else:
        check(not marker.exists() and not verify, f"Missing metadata for {video}")
    if marker.exists():
        info = read(marker)
        check(all(info[k] == v for k, v in identity.items()), f"Changed input {video}")
        check(path.stat().st_size == BYTES and digest(path) == info["sha256"], f"Corrupt {path}")
        return video, info["sha256"]
    check(not verify, f"Missing {marker}")
    stat = movie.stat()
    if have_record:
        check([stat.st_size, stat.st_mtime_ns] == meta["source"][0], f"Source changed {video}")
    cap = cv2.VideoCapture(str(movie), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    sha = hashlib.sha256()
    try:
        check(cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1800, str(movie))
        with atomic(path, binary=True) as out:
            for n in range(1, FRAMES[-1] + 1):
                check(cap.grab(), f"Decode {video}/{n}")
                if (n - 1) % FRAMES.step >= 3:
                    continue
                ok, frame = cap.retrieve()
                check(ok, f"Read {video}/{n}")
                rgb = cv2.cvtColor(resize(frame), cv2.COLOR_BGR2RGB)
                check(out.write(rgb) == FRAME, f"Short write {video}/{n}")
                sha.update(rgb)
            check(out.tell() == BYTES and movie.stat().st_mtime_ns == stat.st_mtime_ns, video)
    finally:
        cap.release()
    if not have_record:
        from motsynth_records import make_record
        clips = np.memmap(path, dtype=np.uint8, mode="r", shape=(len(FRAMES), 3, 384, 672, 3))
        meta = make_record(ROOT, SOURCE, video, clips, FRAMES, png_digest)
        identity = dict(source=meta["video_sha256"], frames=COUNT, record=digest(record))
    save_json(marker, dict(**identity, sha256=sha.hexdigest()))
    return video, sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(args.workers > 0, "Positive worker count required")
    groups = partition()
    videos = sorted(v for v, s in groups.items() if s == "train")
    start = time.monotonic()
    with lock(CACHE / ".build.lock"):
        build_metadata = not (ROOT / "bayer3/manifest.json").exists()
        check(not (args.verify and build_metadata), "Missing MOTSynth metadata")
        pending = sum(not (CACHE / (v + ".json")).exists() for v in videos)
        if not args.verify:
            check(shutil.disk_usage(CACHE).free >= pending * BYTES, "Insufficient space")
        hashes = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(convert, v, args.verify) for v in videos]
            for job in as_completed(jobs):
                video, sha = job.result()
                hashes[video] = sha
                print(f"{len(hashes)}/{len(videos)} {video} {time.monotonic()-start:.1f}s", flush=True)
            if build_metadata:
                from motsynth_records import complete_metadata
                complete_metadata(SOURCE, ROOT, groups, pool)
        manifest = read(ROOT / "rgb/manifest.json")
        recipe = digest(ROOT / "recipe.json")
        check(manifest["recipe"] == recipe, "Wrong metadata")
        check([v["video"] for v in manifest["videos"] if v["split"] == "train"] == videos, "Split")
        index = dict(recipe=recipe, stride=FRAMES.step, first=FRAMES[0], offsets=[-2,-1,0],
                     frames={v: COUNT for v in videos}, sha256={v: hashes[v] for v in videos})
        path = CACHE / "manifest.json"
        if args.verify:
            check(read(path) == index, "Cache changed")
        else:
            save_json(path, index)
        print(len(videos) * COUNT, "frames", CACHE)


if __name__ == "__main__":
    main()
