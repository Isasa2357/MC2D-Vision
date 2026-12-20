"""Compare each regenerated video with its original SHA-256 record."""

import hashlib
import json
from pathlib import PureWindowsPath
import shutil
import subprocess

from experiment import (
    CFG, DATA, ROOT, dataset_key, dataset_yaml, descriptor, first_frame,
    metadata_file, parser, selections, summary, videos,
)
import yaml


def output_files(mode, split, seq, dt=1):
    folder = DATA / dataset_key(mode, dt)
    for kind, suffix in (("images", ".png"), ("labels", ".txt")):
        directory = folder / kind / split / seq
        expected = [f"{i:05d}{suffix}" for i in range(first_frame(split, dt), CFG["frames_per_video"])]
        if not directory.is_dir() or sorted(p.name for p in directory.iterdir()) != expected:
            raise ValueError(f"Missing or unexpected files in {directory}")
        for name in expected:
            yield directory / name
    yield folder / "info" / split / f"{seq}.json"


def video_hash(mode, split, seq, dt=1):
    sha = hashlib.sha256()
    for path in output_files(mode, split, seq, dt):
        sha.update(path.name.encode())
        sha.update(hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


def local_dataset_yaml(stage, mode):
    """Keep the Windows descriptor intact. Translate only a verified drive path for WSL."""
    path = dataset_yaml(stage, mode)
    expected = descriptor(stage, mode)
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    if saved == expected:
        return path
    source = saved.get("path") if isinstance(saved, dict) else None
    if (isinstance(source, str) and PureWindowsPath(source).is_absolute()
            and expected["path"].startswith("/") and shutil.which("wslpath")):
        saved["path"] = subprocess.check_output(["wslpath", "-u", source], text=True).strip()
    if saved != expected:
        raise ValueError(f"Run prepare_dataset.py for {stage}/{mode} first")
    local = ROOT / ".runtime" / mode / path.name
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(yaml.safe_dump(expected, sort_keys=False), encoding="utf-8")
    return local


def verify(stage, mode, dt=1):
    storage = dataset_key(mode, dt)
    checks = metadata_file("checksums", dt)
    if not checks.is_file():
        raise FileNotFoundError(f"Prepare {stage}/{storage} first. Missing {checks}")
    records = json.loads(checks.read_text(encoding="utf-8"))["videos"]
    path = local_dataset_yaml(stage, storage)
    for split, seq, _ in videos(stage):
        key = f"{storage}/{split}/{seq}"
        if key not in records or records[key] != video_hash(mode, split, seq, dt):
            raise ValueError(f"Unrecorded or changed dataset: {key}")
    print(f"{stage}/{storage}: SHA-256 OK")
    return path


if __name__ == "__main__":
    args = parser(__doc__, multiple=True).parse_args()
    summary(args)
    if not args.dry_run:
        for mode in selections(args):
            verify(args.stage, mode, args.dt)
