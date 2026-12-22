"""Read identical images and annotations for both detectors without resizing."""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from runs import check, digest, read


class Images(Dataset):
    def __init__(self, base, run, split, items, labels):
        self.root = base / run.format / "images"
        self.shape = (run.height, run.width, 3)
        self.entries = [(i["id"], i["file_name"]) for i in items]
        self.labels = labels

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        image_id, name = self.entries[index]
        path = self.root / name
        frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Bad input: {path}")
        # For bayer3 this restores t-2,t-1,t in the model's three channels.
        pixels = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return pixels, image_id, self.labels.get(image_id, torch.empty((0, 5)))


def collate(batch):
    images, ids, labels = zip(*batch)
    # Never send tensors owned by Images.labels directly through the worker queue.
    # PyTorch shares their storage in place, retaining one FD per cached image.
    # Each batch owns a fresh storage. Views preserve image order and empty targets.
    targets = torch.cat(labels, dim=0).split([len(t) for t in labels])
    return torch.stack(images).permute(0, 3, 1, 2), ids, targets


def dataset(run, base, manifest, classes, split, *, diagnostics=False):
    path = base / "annotations" / f"instances_{split}.json"
    check(digest(path) == manifest["coco_sha256"][split], f"COCO hash mismatch: {path}")
    data = read(path)
    check(data["categories"] == classes, "COCO categories differ from recipe")
    images = data["images"]
    expected = sum(v["samples"] for v in manifest["videos"] if v["split"] == split)
    check(len(images) == expected and all(i["width"] == run.width and i["height"] == run.height
                                         and i["file_name"].startswith(split + "/")
                                         for i in images), f"Wrong images: {path}")
    if run.smoke:
        # Spread the four diagnostic images across videos.
        indices = np.linspace(0, len(images) - 1, min(4, len(images)), dtype=int)
        images = data["images"] = [images[k] for k in indices]
        selected = {i["id"] for i in images}
        data["annotations"] = [a for a in data["annotations"] if a["image_id"] in selected]
    labels = {}
    if split == "train" or diagnostics:
        for obj in data["annotations"]:
            if obj["iscrowd"]:
                continue
            x, y, w, h = obj["bbox"]
            labels.setdefault(obj["image_id"], []).append(
                [obj["category_id"] - 1, (x + w/2)/run.width, (y + h/2)/run.height, w/run.width, h/run.height])
        labels = {k: torch.tensor(v, dtype=torch.float32) for k, v in labels.items()}
    if split == "train":
        if not diagnostics:
            data = None
        else:
            # Stable across input formats, seeds and architectures. Never subsample training.
            stride = max(1, (len(images) + 543) // 544)
            data["images"] = images[::stride]
            keep = {i["id"] for i in data["images"]}
            data["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
    return Images(base, run, split, images, labels), data


def loader(ds, run, workers, device, shuffle=False):
    cv2.setNumThreads(1)
    # A sampler generator independent of worker seeds makes epoch restarts reproducible.
    generator = torch.Generator()
    sampler = torch.utils.data.RandomSampler(ds, generator=generator) if shuffle else None
    return DataLoader(ds, batch_size=run.settings["batch"], num_workers=workers,
                      sampler=sampler, pin_memory=device.type == "cuda", collate_fn=collate,
                      persistent_workers=workers > 0, generator=torch.Generator().manual_seed(run.seed))
