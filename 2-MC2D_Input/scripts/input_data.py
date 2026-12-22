"""Frame-aligned PNG and detection annotation generation. No GPU required."""

from collections import deque
import hashlib
import json
import math
import sys

import cv2
import numpy as np

from datasets.sources import ROOT, animal_boxes, mot_boxes, require

sys.path.insert(0, str(ROOT.parent))
from common.bayer import rggb
from common.grayscale import grayscale
from common.image_utils import letterbox

MODES = ("rgb", "gray1", "bayer1", "bayer3")


def images_at_t(rgb, history, modes):
    """Return three-channel arrays in model (RGB) order, never OpenCV order."""
    for mode in modes:
        if mode == "rgb":
            yield mode, rgb
        elif mode == "bayer3":
            yield mode, np.stack(history, axis=-1)
        else:
            plane = history[-1] if mode == "bayer1" else grayscale(rgb)
            yield mode, cv2.merge((plane, plane, plane))


def detection_labels(objects, width, height, scale, offset, size, image_id):
    """Project clipped source xywh into padded image pixels and normalized YOLO xywh."""
    lines, annotations = [], []
    sx, sy = map(float, scale)
    dx, dy = map(int, offset)
    for category, track, crowd, box in objects:
        x, y, w, h = box
        require(all(map(math.isfinite, box)), f"Non-finite box: {box}")
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, width), min(y + h, height)
        if x2 <= x1 or y2 <= y1:
            continue
        left, top = x1 * sx + dx, y1 * sy + dy
        bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
        # Category IDs are 1..K in both source datasets, and 0..K-1 for training.
        if not crowd:
            coords = ((left + bw / 2) / size, (top + bh / 2) / size, bw / size, bh / size)
            lines.append(str(category - 1) + " " + " ".join(f"{v:.10g}" for v in coords) + "\n")
        annotations.append(dict(image_id=image_id, category_id=category, track_id=track,
                                bbox=[left, top, bw, bh], area=bw * bh, iscrowd=crowd))
    return "".join(lines).encode("ascii"), annotations


def dirs(base, video):
    return tuple(base / kind / video.split / video.name for kind in ("images", "labels"))


def update_hash(digest, content):
    digest.update(len(content).to_bytes(8, "big"))
    digest.update(content)


def video_hash(base, video, count):
    digest = hashlib.sha256()
    images, labels = dirs(base, video)
    for folder, ext in ((images, ".png"), (labels, ".txt")):
        expected = {f"{i:06d}{ext}" for i in range(3, count + 3)}
        require({p.name for p in folder.iterdir()} == expected, f"Unexpected file list: {folder}")
    for i in range(3, count + 3):
        update_hash(digest, (images / f"{i:06d}.png").read_bytes())
        update_hash(digest, (labels / f"{i:06d}.txt").read_bytes())
    return digest.hexdigest()


def convert(video, index, size, limit, output, modes, compare=False):
    """Decode one sequence once. All formats share the same boxes and sample times."""
    cap = cv2.VideoCapture(str(video.movie), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise OSError(f"Cannot open {video.movie}")
    try:
        width, height, count = (int(cap.get(k)) for k in
                                (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                 cv2.CAP_PROP_FRAME_COUNT))
        require(width > 0 and height > 0 and 2 < count < 1_000_000, str(video.movie))
        if video.mot:
            boxes = mot_boxes(video, count, width, height)
        else:
            boxes = animal_boxes(video, count)
        result = convert_frames(video, index, size, limit, output, modes, compare,
                                width, height, count, boxes, lambda _: cap.read()[1])
        if (not limit or limit + 2 >= count):
            require(not cap.read()[0], f"Unexpected extra frames: {video.movie}")
        return result
    finally:
        cap.release()


def convert_frames(video, index, size, limit, output, modes, compare,
                   width, height, count, boxes, read_frame):
    """Apply identical geometry, time ordering, output formats and checks to JPEG and video."""
    stop = min(count, limit + 2) if limit else count
    paths = {m: dirs(output / m, video) for m in modes}
    if not compare:
        for images, labels in paths.values():
            for folder in (images, labels):
                folder.mkdir(parents=True, exist_ok=True)
    digests = {m: hashlib.sha256() for m in modes}
    history = deque(maxlen=3)
    records, annotations = [], []
    for frame in range(1, stop + 1):
        bgr = read_frame(frame)
        if bgr is None or bgr.shape != (height, width, 3):
            raise ValueError(f"Decode error: {video.name} frame {frame}")
        # The same RGB geometry is used for all four outputs, before RGGB sampling.
        rgb, scale, offset = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), size)
        history.append(rggb(rgb))
        if frame < 3:
            continue
        image_id = index * 1_000_000 + frame
        label, objects = detection_labels(boxes.get(frame, ()), width, height,
                                          scale, offset, size, image_id)
        annotations.extend(objects)
        name = f"{frame:06d}"
        records.append(dict(id=image_id, width=size, height=size, video=video.name,
                            frame_n=frame, t=frame - 1,
                            file_name=f"{video.split}/{video.name}/{name}.png"))
        for mode, array in images_at_t(rgb, history, modes):
            images, labels = paths[mode]
            img_path = images / (name + ".png")
            txt_path = labels / (name + ".txt")
            # Both PIL RGB and Ultralytics with its BGR->RGB flip see [t-2, t-1, t].
            bgr_out = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            if compare:
                actual = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                require(np.array_equal(actual, bgr_out), f"Pixel mismatch: {img_path}")
                require(txt_path.read_bytes() == label, f"Label mismatch: {txt_path}")
            else:
                ok, png = cv2.imencode(".png", bgr_out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError(f"PNG encoding failed: {img_path}")
                img_path.write_bytes(png)
                txt_path.write_bytes(label)
                update_hash(digests[mode], png)
                update_hash(digests[mode], label)
    positives = sum(1 - a["iscrowd"] for a in annotations)
    meta = dict(video=video.name, split=video.split, frames=count, samples=len(records),
                source_size=[width, height], scale=scale.tolist(), pad_xy=offset.tolist(),
                boxes=positives, crowd=len(annotations) - positives)
    return (dict(meta=meta, images=records, annotations=annotations),
            {m: d.hexdigest() for m, d in digests.items()})


def coco_chunks(records, categories):
    """Serialize one video at a time to keep peak memory independent of split size."""
    yield b'{"info":{},"categories":' + json.dumps(categories).encode()
    for key in ("images", "annotations"):
        yield (',"'+key+'":[').encode()
        number = 0
        for path in records:
            items = json.loads(path.read_bytes())[key]
            if not items:
                continue
            if key == "annotations":
                for i, item in enumerate(items, number + 1):
                    item["id"] = i
            if number:
                yield b','
            yield json.dumps(items, separators=(",", ":"), allow_nan=False).encode()[1:-1]
            number += len(items)
        yield b']'
    yield b'}\n'
