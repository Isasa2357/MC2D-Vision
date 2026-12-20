"""Prepare lossless MC2D images and YOLO Pose labels for one experiment."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
from threading import Event
from time import monotonic

import cv2
import numpy as np
import yaml

from experiment import (
    CFG, CONFIG, DATA, META, ROOT, dataset_key, dataset_yaml, descriptor, digest,
    first_frame, metadata_file, parser,
    save_json, selections, summary, videos,
)
from verify_dataset import video_hash

sys.path.insert(0, str(ROOT.parent))
from common.bayer import rggb
from common.grayscale import grayscale
from common.image_utils import letterbox


def labels(coords, dimensions, scale, offset, mask):
    """Compute the box before replacing out-of-frame keypoints with zeroes."""
    if coords.shape != (2, 22, 2) or not np.isfinite(coords).all():
        raise ValueError("Invalid hand coordinates")
    lines, info = [], []
    for side, hand in enumerate(coords):
        # Keep annotated hands under occlusion and mark them for analysis.
        missing_mask = not cv2.countNonZero(cv2.inRange(mask, 2 + 7*side, 7 + 7*side))
        if not hand.any() and missing_mask:
            continue
        xy = hand[1:, ::-1] * dimensions
        inside = ((xy >= 0) & (xy < dimensions)).all(axis=1)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        length = float(max(hi - lo))
        if not inside.any() or length <= 0:
            raise ValueError("Hand without a valid keypoint or box")
        margin = CFG["box_margin"] * length
        lo = np.maximum(0, lo - margin)
        hi = np.minimum(dimensions, hi + margin)
        center = ((lo + hi) / 2 * scale + offset) / CFG["size"]
        extent = (hi - lo) * scale / CFG["size"]
        keypoints = np.zeros((21, 3))
        keypoints[inside, :2] = (xy[inside] * scale + offset) / CFG["size"]
        keypoints[inside, 2] = 2
        row = np.concatenate((center, extent, keypoints.ravel()))
        lines.append("0 " + " ".join(f"{v:.10g}" for v in row))
        info.append({"side": side, "long_side_px": length, "empty_mask": missing_mask})
    return "".join(line + "\n" for line in lines), info


def generate(modes, split, seq, source, stop, dt=1):
    """Own one video, sharing decoding and label calculation between formats."""
    outputs = {}
    for mode in modes:
        base = DATA / dataset_key(mode, dt)
        paths = (base / "images" / split / seq, base / "labels" / split / seq, base / "info" / split)
        for directory in paths:
            directory.mkdir(parents=True, exist_ok=True)
        outputs[mode] = paths
    windows = {mode[:-1]: deque(maxlen=2 * dt + 1) for mode in modes if mode != "rgb"}
    hands = {}
    start = first_frame(split, dt)
    for t in range(CFG["frames_per_video"]):
        if stop.is_set():
            return
        frame = source / f"{t:05d}"
        bgr = cv2.imread(str(frame / "color_new.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read image at {frame}")
        size = np.array(bgr.shape[1::-1])
        rgb, scale, offset = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), CFG["size"], CFG["padding"])
        if "bayer" in windows:
            windows["bayer"].append(rggb(rgb))
        if "gray" in windows:
            windows["gray"].append(grayscale(rgb))
        if t < start:
            continue
        coords = np.load(frame / "location_2d.npy", allow_pickle=False)
        mask = cv2.imread(str(frame / "gt_seg.png"), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != bgr.shape:
            raise ValueError(f"Invalid mask at {frame}")
        label, hands[frame.name] = labels(coords, size, scale, offset, mask[:, :, 0])
        for mode, (images, targets, _) in outputs.items():
            image = rgb
            if mode != "rgb":
                window = windows[mode[:-1]]
                planes = [window[0], window[dt], window[-1]] if mode.endswith("3") else [window[-1]] * 3
                image = np.stack(planes, axis=-1)
            # Ultralytics converts BGR back to RGB, restoring t-2*dt, t-dt, t.
            output = images / f"{frame.name}.png"
            if not cv2.imwrite(str(output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot save {output}")
            (targets / f"{frame.name}.txt").write_bytes(label.encode("ascii"))
    for _, _, info in outputs.values():
        save_json(info / f"{seq}.json", hands)


def prepare_video(split, seq, source, expected, refresh, stop, dt):
    """Return verified hashes to the sole metadata writer in the main thread."""
    pending = []
    for mode, previous in expected.items():
        if stop.is_set():
            return
        if previous and not refresh:
            try:
                if video_hash(mode, split, seq, dt) == previous:
                    continue
            except (FileNotFoundError, ValueError):
                pass
        pending.append(mode)
    if pending:
        generate(pending, split, seq, source, stop, dt)
    hashes = {}
    for mode in pending:
        if stop.is_set():
            return
        key = f"{dataset_key(mode, dt)}/{split}/{seq}"
        actual = video_hash(mode, split, seq, dt)
        if expected[mode] is not None and actual != expected[mode]:
            raise ValueError(f"Regenerated data differs from reference: {key}")
        hashes[key] = actual
    return hashes


def main():
    cli = parser(__doc__, multiple=True)
    cli.add_argument("--workers", "-j", type=int, default=min(8, os.cpu_count() or 1),
                     help="Parallel videos (default: up to 8 CPUs, 1 for serial processing)")
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("--workers must be at least 1")
    summary(args)
    groups = list(videos(args.stage))
    modes = selections(args)
    workers = min(args.workers, len(groups))
    print(f"Workers: {workers} (one video per worker)", flush=True)
    for _, _, source in groups:
        if not source.is_dir():
            raise FileNotFoundError(source)
    if args.dry_run:
        return
    dt = args.dt
    manifest_path = metadata_file("manifest", dt)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    files = [CONFIG, META / "split.json",
             *sorted((ROOT.parent / "common").glob("*.py")), ROOT / "scripts/prepare_dataset.py",
             ROOT / "scripts/experiment.py"]
    fingerprint = {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in files}
    # Different machines may use different CUDA wheels. Only invalidate the
    # cache when the recipe changes, and compare rebuilt data to the same hashes.
    # Older interrupted runs may have checksums but no final manifest yet.
    previous = manifest.get("recipe", fingerprint)
    # The original 498-frame recipe is byte-compatible for train/val. Migrate
    # only this known pair of source revisions, still checking every video hash.
    if dt == 1 and manifest.get("version") == 1:
        legacy = {
            f"{ROOT.name}/scripts/experiment.py": "2af353b4c8567048c49b0bc94616ae9acfc97163d91babd7f5de085ea29fe522",
            f"{ROOT.name}/scripts/prepare_dataset.py": "e47b4e1e7a57f715d3e327520c1aca568a003d5d45b98137cb896a3e7e3c5780",
        }
        if previous == {**fingerprint, **legacy}:
            previous = fingerprint
    refresh = previous != fingerprint
    last = CFG["frames_per_video"] - 1
    manifest.update(version=2, dt=dt, source=CFG["source"], frames_per_video=last + 1,
                    target_frame=[first_frame("train", dt), last],
                    test_target_frame=[first_frame("test", dt), last])
    manifest.setdefault("initial_uv_lock_sha256", digest(ROOT.parent / "uv.lock"))
    checks = metadata_file("checksums", dt)
    if not checks.exists() and manifest_path.exists():
        raise FileNotFoundError(f"Restore the missing checksum index: {checks}")
    index = (json.loads(checks.read_text(encoding="utf-8")) if checks.exists()
             else {"algorithm": "sha256", "videos": {}})
    records = index["videos"]
    cv2.setNumThreads(1)  # Avoid nested OpenCV thread pools.
    stop = Event()
    start = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        try:
            for split, seq, source in groups:
                expected = {mode: records.get(f"{dataset_key(mode, dt)}/{split}/{seq}") for mode in modes}
                job = pool.submit(prepare_video, split, seq, source, expected, refresh, stop, dt)
                jobs[job] = f"{split}/{seq}"
            for count, job in enumerate(as_completed(jobs), 1):
                try:
                    hashes = job.result()
                except Exception as exc:
                    raise RuntimeError(f"Failed on {jobs[job]}: {exc}") from exc
                if hashes:
                    records.update(hashes)
                    save_json(checks, {**index, "videos": dict(sorted(records.items()))})
                print(f"[{count}/{len(groups)}] {jobs[job]} generated={len(hashes)} "
                      f"reused={len(modes)-len(hashes)} elapsed={monotonic()-start:.1f}s", flush=True)
        except BaseException:
            stop.set()
            for job in jobs:
                job.cancel()
            raise
    for mode in modes:
        storage = dataset_key(mode, dt)
        dataset_yaml(args.stage, storage).write_text(
            yaml.safe_dump(descriptor(args.stage, storage), sort_keys=False), encoding="utf-8"
        )
    manifest["recipe"] = fingerprint
    save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
