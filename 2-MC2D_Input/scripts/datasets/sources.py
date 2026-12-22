"""Load the pinned video selections and source-frame detection labels."""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from . import animaltrack

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"animaltrack": "AnimalTrack", "motsynth": "MOTSynth"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Video:
    name: str
    split: str
    movie: Path
    labels: Path
    movie_hash: str
    labels_hash: str
    mot: dict | None = None


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def categories(dataset):
    if dataset == "animaltrack":
        return animaltrack.coco_categories()
    return [{"id": 1, "name": "person"}]


def selection(dataset, source):
    meta = ROOT / "metadata" / dataset
    animal = dataset == "animaltrack"
    split = load(meta / ("proposed_split.json" if animal else "split.json"))
    names = [s for part in SPLITS for s in split[part]]
    require(set(split) == set(SPLITS) and len(names) == len(set(names)), "Invalid video split")
    sums = {}
    for line in (meta / "checksums.sha256").read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        sums[path] = checksum
    if animal:
        for part in ("train", "test"):
            subset = split[part] + (split["val"] if part == "train" else [])
            for kind, suffix in (("videos", ".mp4"), ("gt", "_gt.txt")):
                path = f"train_test_splits/{kind}_{part}.txt"
                require(sha256(source / path) == sums[path], f"SHA-256 mismatch: {path}")
                actual = (source / path).read_text().splitlines()
                require(sorted(actual) == sorted(s + suffix for s in subset), path)
        for part in SPLITS:
            species = {s.rsplit("_", 1)[0] for s in split[part]}
            require(species == set(animaltrack.CLASS_NAMES), f"Missing species: {part}")
    else:
        with (meta / "sequences.csv").open() as f:
            rows = {r["sequence_id"]: r for r in csv.DictReader(f)}
        require(set(names) == set(rows), "MOTSynth split differs from sequences.csv")

    videos = []
    for part in SPLITS:
        for s in split[part]:
            if animal:
                movie = f"Whole_AnimalTrack/videos_all/{s}.mp4"
                label = f"Whole_AnimalTrack/gt_all/{s}_gt.txt"
                row = None
            else:
                row = rows[s]
                require(row["split"] == part, f"Wrong split: {s}")
                movie, label = row["video_path"], row["annotation_path"]
            for path in (movie, label):
                if not (source / path).is_file():
                    raise FileNotFoundError(source / path)
            videos.append(Video(s, part, source / movie, source / label,
                                sums[movie], sums[label], row))
    return videos


def check_source(video):
    for path, expected in ((video.movie, video.movie_hash), (video.labels, video.labels_hash)):
        require(sha256(path) == expected, f"SHA-256 mismatch: {path}")


def animal_boxes(video, count):
    boxes = defaultdict(list)
    seen = set()
    with video.labels.open() as f:
        for row in csv.reader(f):
            frame, track = map(int, row[:2])
            category = int(row[7])
            name = animaltrack.CLASS_NAMES[animaltrack.to_model_id(category)]
            require(len(row) == 9 and row[6] == "1" and name == video.name.rsplit("_", 1)[0],
                    f"Bad AnimalTrack label: {video.name} {row}")
            require(1 <= frame <= count and (frame, track) not in seen,
                    f"Invalid or repeated track: {video.name} {frame}/{track}")
            seen.add((frame, track))
            boxes[frame].append((category, track, 0, tuple(map(float, row[2:6]))))
    require(len(boxes) == count, f"Incomplete labels: {video.name}")
    return boxes


def mot_boxes(video, count, width, height):
    # IDs are not frame numbers. Only frame_n is aligned with the decoded MP4.
    data = load(video.labels)
    info = data["info"]
    require(str(info["seq_name"]).zfill(3) == video.name and count == int(video.mot["frames"]),
            f"Wrong MOTSynth sequence: {video.name}")
    frames = {}
    for image in data["images"]:
        require((image["width"], image["height"]) == (width, height), video.name)
        require(image["id"] not in frames, f"Duplicate image: {video.name}")
        frames[image["id"]] = image["frame_n"]
    require(sorted(frames.values()) == list(range(1, count + 1)),
            f"Incomplete frames: {video.name}")
    boxes = defaultdict(list)
    for obj in data["annotations"]:
        frame = frames[obj["image_id"]]
        if obj["category_id"] == 1:
            crowd = obj["iscrowd"]
            require(crowd in (0, 1), f"Invalid iscrowd: {video.name}")
            boxes[frame].append((1, obj["ped_id"], crowd, obj["bbox"]))
    return boxes
