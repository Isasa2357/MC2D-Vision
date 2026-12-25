"""Deterministic, one-factor RGB transforms followed by sensor sampling."""

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from plan import MOT, cache_path, FRAME, STRENGTH, METHODS, check
from common.bayer import rggb
from detection_data import collate

W, H = 672, 384
PAD = (114, 114, 114)
CENTER = (W / 2, H / 2)
SCALE = np.array([W, H], dtype=np.float64)


def shift(x, y):
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def project(labels, mat, clip=(0, 0, W, H)):
    """Warp all four box corners in edge coordinates. Class -1 denotes crowd."""
    if not len(labels):
        return labels
    center, half = labels[:, 1:3] * SCALE, labels[:, 3:] * SCALE / 2
    points = center[:, None, :] + half[:, None, :] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    warped = cv2.perspectiveTransform(points, mat)
    lo, hi = warped.min(1), warped.max(1)
    full = (hi - lo).prod(1)
    lo = np.maximum(lo, clip[:2])
    hi = np.minimum(hi, clip[2:])
    wh = hi - lo
    # Drop only severely truncated positives. Retain any visible crowd.
    keep = (wh > 0).all(1) & ((labels[:, 0] < 0) | (wh.prod(1) >= 0.1 * full))
    return np.column_stack((labels[:, 0], (lo + hi) / (2 * SCALE), wh / SCALE))[keep].astype(np.float32)


def geometry(method, rng):
    a = STRENGTH[method]
    mat = np.eye(3)
    if method == "flip":
        return np.array([[-1.0, 0.0, W], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    if method == "translate":
        return shift(*(rng.uniform(-a, a, 2) * SCALE))
    if method == "scale":
        mat[0, 0] = mat[1, 1] = rng.uniform(1 - a, 1 + a)
    elif method == "rotate":
        mat[:2] = cv2.getRotationMatrix2D((0.0, 0.0), rng.uniform(-a, a), 1.0)
    elif method == "perspective":
        mat[2, :2] = rng.uniform(-a, a, 2)
    else:
        raise ValueError(method)
    return shift(*CENTER) @ mat @ shift(-W / 2, -H / 2)


def warp(image, mat, size=(W, H)):
    # Boxes use edges at 0 and W; OpenCV samples pixel centers at 0 and W-1.
    m = shift(-0.5, -0.5) @ mat @ shift(0.5, 0.5)
    if m[2, 0] == m[2, 1] == 0:
        return cv2.warpAffine(image, m[:2], size, borderValue=PAD)
    return cv2.warpPerspective(image, m, size, borderValue=PAD)


def colour(rgb, method, delta):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    j = ("hue", "saturation", "value").index(method)
    plane = hsv[:, :, j]
    x = np.arange(256)
    lut = (x + round(180 * delta)) % 180 if j == 0 else np.clip(np.rint(x * (1 + delta)), 0, 255)
    hsv[:, :, j] = cv2.LUT(plane, lut.astype(np.uint8))
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    result[:3] = result[-3:] = PAD
    return result


def encode(frames, fmt):
    if fmt == "rgb":
        return frames[-1]
    if fmt == "bayer1":
        a = rggb(frames[-1])
        return cv2.merge((a, a, a))
    check(fmt == "bayer3" and len(frames) == 3, "Bad temporal input")
    return cv2.merge([rggb(im) for im in frames])


def mosaic(clips, labels, rng):
    """Four synchronized crops, same four source clips for all three instants."""
    cx, cy = np.rint(rng.uniform(0.35, 0.65, 2) * SCALE).astype(int)
    dst = [np.empty((H, W, 3), np.uint8) for _ in clips[0]]
    boxes = []
    for frames, targets, rect in zip(
        clips, labels, [(0, 0, cx, cy), (cx, 0, W, cy), (0, cy, cx, H), (cx, cy, W, H)], strict=True
    ):
        x, y, x1, y1 = rect
        w, h = x1 - x, y1 - y
        r = max(w / W, h / H)
        mat = np.array([[r, 0.0, (w - r * W) / 2], [0.0, r, (h - r * H) / 2], [0.0, 0.0, 1.0]])
        for out, src in zip(dst, frames, strict=True):
            out[y:y1, x:x1] = warp(src, mat, (w, h))
        boxes.append(project(targets, shift(x, y) @ mat, rect))
    return dst, np.concatenate(boxes)


def apply(method, clips, labels, rng, alpha):
    frames, boxes = clips[0], labels[0]
    if method == "none":
        return frames, boxes
    if method == "mosaic":
        return mosaic(clips, labels, rng)
    if method == "mixup":
        mixed = [cv2.addWeighted(a, alpha, b, 1 - alpha, 0) for a, b in zip(frames, clips[1], strict=True)]
        return mixed, np.concatenate(labels)
    if method in ("value", "hue", "saturation"):
        a = STRENGTH[method]
        delta = rng.uniform(-a, a)
        return [colour(src, method, delta) for src in frames], boxes
    mat = geometry(method, rng)
    return [warp(src, mat) for src in frames], project(boxes, mat)


class Augmented:
    def __init__(self, source, run, crowds, force=False):
        self.entries = source.entries
        self.root = source.root
        self.run = run
        self.force = force
        self.cache = cache_path(run.dataset)
        self.epoch = torch.zeros(1, dtype=torch.int64).share_memory_()
        check(len(self.entries) >= 4, "At least four training images required")
        self.src = []
        self.fds = {}
        empty = np.empty((0, 5), np.float32)
        for image_id, name in self.entries:
            path = Path(name)
            video, n = path.parent.name, int(path.stem)
            check(n >= 3 and path.parts[0] == "train", name)
            if run.dataset == MOT:
                check(video.isdigit() and len(video) == 3 and n in range(3, 1801, 20), name)
                # Map the one-based target frame (3, 23, ..., 1783) to its
                # one-based position (3, 6, ..., 270) in the packed RGB file.
                n = 3 * (1 + (n - 3) // 20)
            else:
                check(video.startswith("MVI_"), name)
            targets = source.labels[image_id].numpy() if image_id in source.labels else empty
            if image_id in crowds:
                targets = np.concatenate((targets, np.asarray(crowds[image_id], dtype=np.float32)))
            self.src.append((video, n, targets))

    def __len__(self):
        return len(self.entries)

    def __del__(self):
        for fd in getattr(self, "fds", {}).values():
            os.close(fd)

    def clip(self, index, count):
        video, n, _ = self.src[index]
        if video not in self.fds:
            self.fds[video] = os.open(self.cache / (video + ".rgb"), os.O_RDONLY)
        raw = os.pread(self.fds[video], count * FRAME, (n - count) * FRAME)
        check(len(raw) == count * FRAME, f"Short RGB read {video}/{n}")
        return np.frombuffer(raw, np.uint8).reshape(count, H, W, 3)

    def __getitem__(self, index):
        method = self.run.method
        image_id = self.entries[index][0]
        rng = np.random.default_rng([self.run.seed, int(self.epoch[0]), image_id, METHODS.index(method)])
        if method in ("mosaic", "mixup", "flip") and rng.random() >= STRENGTH[method] and not self.force:
            method = "none"
        count = 3 if self.run.format == "bayer3" else 1
        n = {"mosaic": 4, "mixup": 2}.get(method, 1)
        indices = [index]
        while len(indices) < n:
            j = int(rng.integers(len(self)))
            if j not in indices:
                indices.append(j)
        clips = [self.clip(i, count) for i in indices]
        labels = [self.src[i][2] for i in indices]
        alpha = rng.beta(32.0, 32.0) if method == "mixup" else 0.0
        frames, boxes = apply(method, clips, labels, rng, alpha)
        pixels = encode(frames, self.run.format)
        valid = boxes[:, 0] >= 0
        positives = boxes[valid]
        targets = torch.from_numpy(positives)
        area = positives[:, 3] * positives[:, 4] * (W * H)
        small = int((area < 32**2).sum())
        large = int((area >= 96**2).sum())
        change = 0.0
        if method != "none":
            orig = encode(clips[0], self.run.format)
            change = sum(cv2.mean(cv2.absdiff(pixels, orig))[:3]) / 3
        meta = (
            int(method != "none"),
            n * count,
            sum(map(len, labels)) - len(boxes),
            int((~valid).sum()),
            change,
            alpha,
            small,
            len(area) - small - large,
            large,
        )
        return torch.from_numpy(pixels if pixels.flags.writeable else pixels.copy()), image_id, targets, meta


def pack(batch):
    return (*collate([x[:3] for x in batch]), np.sum([x[3] for x in batch], axis=0))
