"""Input and parameter transformations shared by the trainer, probe and evaluation."""
import hashlib
import math

import torch
from torch import nn

from plan import check, digest
from models.detectors import build
from train import same_state

STEM = "model.0.conv.weight"


class Planes:
    def __init__(self, images, run):
        self.source, self.run = images, run
        self.entries, self.root = images.entries, images.root

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        x, image_id, labels = self.source[index]
        if self.run.format != "rgb":
            check(torch.equal(x[..., 0], x[..., 1]) and torch.equal(x[..., 0], x[..., 2]),
                  f"Nonidentical replicas: {self.entries[index]}")
        if getattr(self.run, "channels", 3) == 1:
            x = x[..., :1].contiguous()
        return x, image_id, labels


def check_input(x, run):
    check(tuple(x.shape[1:]) == (getattr(run, "channels", 3), run.height, run.width),
          f"Unexpected model input {x.shape}")


def architecture(run, classes):
    net = build(run, [c["name"] for c in classes])
    if getattr(run, "channels", 3) == 1:
        old = net.model[0].conv
        check(old.bias is None and old.groups == 1 and old.weight.shape == (32, 3, 3, 3),
              "Unexpected YOLO26s stem")
        net.model[0].conv = nn.Conv2d(1, 32, old.kernel_size, old.stride, old.padding, bias=False)
        net.yaml["channels"] = 1
    return net


def initialize(run, classes, info):
    torch.manual_seed(run.seed)
    model = architecture(run, classes)
    source = digest(run.initial)
    check(info.get("source_initial_sha256", source) == source, "Source initialization changed")
    saved = torch.load(run.initial, weights_only=True, map_location="cpu")
    check(saved["meta"] == dict(group=run.group, classes=classes), "Wrong initial state")
    state = saved["state"]
    check(state[STEM].dtype == torch.float32 and state[STEM].shape == (32, 3, 3, 3),
          "Wrong initial stem")
    if run.channels == 1:
        state[STEM] = state[STEM].sum(1, keepdim=True)
    model.load_state_dict(state, strict=True)
    check(same_state(model.state_dict(), state), "Transformed state mismatch")
    sha = hashlib.sha256()
    for name, value in sorted(state.items()):
        sha.update(f"{name}/{value.dtype}/{tuple(value.shape)}\n".encode())
        sha.update(value.contiguous().numpy().tobytes())
    info.update(source_initial_sha256=source, source_initial_path=str(run.initial),
                input_channels=run.channels, initial_state_sha256=sha.hexdigest())
    return model, sha.hexdigest()


def split_stem(optimizer, stem, run):
    """Preserve all Ultralytics defaults and split before constructing the LR scheduler."""
    group, = [g for g in optimizer.param_groups if any(p is stem for p in g["params"])]
    check(group["param_group"] == "weight" and group["weight_decay"] == run.settings["decay"],
          "Unexpected source optimizer group")
    group["params"] = [p for p in group["params"] if p is not stem]
    new = dict(group, params=[stem], param_group="stem", lr=group["lr"]*run.lr_scale,
               weight_decay=group["weight_decay"]*run.wd_scale)
    new["initial_lr"] = new["lr"]
    optimizer.add_param_group(new)


def check_groups(optimizer, run):
    groups = {g["param_group"]: g for g in optimizer.param_groups}
    stem, base = groups["stem"], groups["weight"]
    check(math.isclose(stem["lr"], base["lr"]*run.lr_scale, abs_tol=1e-15) and
          math.isclose(stem["weight_decay"], run.settings["decay"]*run.wd_scale),
          "Stem LR/WD mismatch during scheduler or resume")
    return stem
