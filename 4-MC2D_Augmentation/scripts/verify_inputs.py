"""Check first/last targets per video against EXP-001 plus forced augmentation cases."""

import argparse
from collections import defaultdict
from dataclasses import replace
import cv2
import numpy as np
import torch

from plan import MOT, UA, add_dataset, read, DATA, FORMATS, METHODS, cache_info, check, inputs, trial
from augment import Augmented, rggb
from detection_data import dataset


def verify(which=UA):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cache_info(which)
    run = trial("rgb", "none", 6, dataset=which)
    ds, _ = dataset(run, run.folder(DATA), *inputs(run, DATA), "train")
    aug = Augmented(ds, run, {}, True)
    aug.epoch[0] = 1
    videos = defaultdict(list)
    for i, (v, n, _) in enumerate(aug.src):
        videos[v].append(i)
    check(len(videos) == (612 if which == MOT else 50), "Invalid split")
    for fmt in FORMATS:
        aug.run = replace(run, format=fmt)
        ds.root = run.folder(DATA) / fmt / "images"
        for video, indices in videos.items():
            if which == MOT:
                from verify_motsynth_cache import png_digest
                base = run.folder(DATA)
                if fmt == "rgb":
                    hashes = read(base / ".records" / (video + ".json"))["meta"]["png"]
                else:
                    hashes = read(base / ".input_records" / (video + ".json"))["hashes"][fmt]
            for pos in (0, -1):
                i = indices[pos]
                c, id2, d, _ = aug[i]
                if which == MOT:
                    id1 = ds.entries[i][0]
                    b = ds.labels.get(id1, torch.empty((0, 5)))
                    check(png_digest(c.numpy()) == hashes[pos], f"{fmt} mismatch at {i}")
                else:
                    a, id1, b = ds[i]
                    check(torch.equal(a, c), f"{fmt} mismatch at {i}")
                check(id1 == id2 and torch.equal(b, d), f"Labels mismatch at {i}")
        print(fmt, f"no augmentation: {2 * len(videos)} samples match pixels, IDs and boxes")
    for method in METHODS[1:]:
        for i in np.linspace(0, len(ds) - 1, 8, dtype=int):
            samples = []
            for fmt in FORMATS:
                aug.run = replace(run, format=fmt, method=method)
                x, im, y, meta = aug[i]
                check(meta[0] == 1 and torch.isfinite(y).all() and (y[:, 3:] > 0).all(), "Box check")
                check(
                    (y[:, 1:3] - y[:, 3:] / 2 >= -1e-6).all()
                    and (y[:, 1:3] + y[:, 3:] / 2 <= 1.000001).all(),
                    "Clip",
                )
                check(torch.equal(aug[i][0], x), "Non-deterministic")
                samples.append((x.numpy(), y, im, meta))
            (rgb, y, k, m), (one, b, l, o), (three, c, j, t) = samples
            check(k == l == j and torch.equal(y, b) and torch.equal(y, c), "Mismatched targets")
            check(m[1] == o[1] == t[1] / 3 and m[5] == o[5] == t[5], "Mismatched mix")
            check(
                np.all(one == rggb(rgb)[:, :, None]) and np.array_equal(one[:, :, 0], three[:, :, 2]), method
            )
            if method == "flip":
                src = aug.clip(i, 3)
                for q in range(3):
                    check(np.array_equal(rggb(src[q, :, ::-1]), three[:, :, q]), "Temporal order")
                expected = aug.src[i][-1].copy()
                expected[:, 1] = 1 - expected[:, 1]
                np.testing.assert_allclose(y.numpy(), expected, atol=1e-6)
        print(method, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset(parser)
    verify(parser.parse_args().dataset)
