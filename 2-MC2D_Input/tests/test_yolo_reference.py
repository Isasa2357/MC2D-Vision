"""Check a real optimization step against the installed Ultralytics trainer."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from models.detectors import adamw, build, criterion, loss_for
from runs import Run


def compare_step(run, names, pixels, labels, device):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import ModelEMA

    cfg = run.settings
    torch.manual_seed(0)
    model = build(run, names).to(device).train()
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = adamw(model, cfg)
    # Use native trainer operations without starting its file-writing training loop.
    ref = object.__new__(DetectionTrainer)
    ref.device = device
    ref.args = model.args
    ref.data = dict(nc=len(names), channels=3, names=dict(enumerate(names)))
    ref.model = ref.get_model("yolo26n.yaml", verbose=False).to(device).train()
    ref.model.args = ref.args
    ref.model.load_state_dict(model.state_dict())
    ref.model.set_head_attr(max_det=cfg["max_det"])
    ref.optimizer = ref.build_optimizer(ref.model, "AdamW", cfg["lr"], cfg["betas"][0], cfg["decay"])
    ref.scaler = torch.amp.GradScaler(device.type, enabled=False)
    ref.ema = ModelEMA(ref.model)
    # Use equal learning rates after warmup, not the zero LR on the first step.
    for epoch in range(1, 4):
        criterion(model, run, epoch)
        rows = torch.cat(labels)
        batch = dict(img=pixels, cls=rows[:, :1].clone(), bboxes=rows[:, 1:].clone(),
                     batch_idx=torch.repeat_interleave(torch.arange(len(labels)), torch.tensor(list(map(len, labels)))))
        x = pixels.to(device).float().div_(255)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            actual, parts = loss_for(model, run, x, labels)
            native = ref.preprocess_batch(batch)
            expected, items = ref.model(native)
        torch.testing.assert_close(x, native["img"], rtol=0, atol=0)
        torch.testing.assert_close(actual, expected.sum(), rtol=0, atol=0)
        torch.testing.assert_close(parts, items, rtol=0, atol=0)
        actual.backward()
        ref.scaler.scale(expected.sum()).backward()
        for a, b in zip(model.parameters(), ref.model.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        opt.step()
        from train import update_ema
        update_ema(ema, model, epoch, cfg)
        ref.optimizer_step()
        ref.model.criterion.update()
        torch.testing.assert_close(model.state_dict(), ref.model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(ema.state_dict(), ref.ema.ema.state_dict(), rtol=0, atol=0)


class ReferenceTest(unittest.TestCase):
    def test_yolo(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        pixels = torch.randint(256, (2, 3, 96, 96), dtype=torch.uint8)
        labels = [torch.tensor([[1., .4, .5, .2, .2]]), torch.empty(0, 5)]
        compare_step(Run("animaltrack", "yolo26n", "rgb", 0), ["a", "b"],
                     pixels, labels, torch.device("cpu"))


def compare_real_data():
    """Optional WSL integration check. Leave the converted dataset and training runs untouched."""
    from tempfile import TemporaryDirectory
    from ultralytics.data.dataset import YOLODataset
    from detection_data import dataset, loader
    from runs import DATA, inputs

    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda")
    run = Run("animaltrack", "yolo26n", "rgb", 0)
    base = run.folder(DATA)
    spec, classes = inputs(run, DATA)
    names = [c["name"] for c in classes]
    for split in ("val", "train"):
        ds, _ = dataset(run, base, spec, classes, split, diagnostics=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            indices = list(range(0, len(ds), max(1, len(ds)//64)))[:64]
            for i, index in enumerate(indices):
                name = ds.entries[index][1]
                for folder, suffix in (("images", ".png"), ("labels", ".txt")):
                    dest = root / folder / f"{i:04d}{suffix}"
                    dest.symlink_to((base / run.format / folder / name).with_suffix(suffix))
            official = YOLODataset(img_path=str(root / "images"), imgsz=384, augment=False,
                                   data={"names": dict(enumerate(names)), "channels": 3})
            for i, index in enumerate(indices):
                row = official[i]
                img, _, labels = ds[index]
                torch.testing.assert_close(img.permute(2, 0, 1), row["img"], rtol=0, atol=0)
                torch.testing.assert_close(labels[:, :1], row["cls"], rtol=0, atol=0)
                torch.testing.assert_close(labels[:, 1:], row["bboxes"], rtol=0, atol=2e-6)
            print(split, len(indices), "images and labels agree with YOLODataset")
    batches = loader(ds, run, 0, device, shuffle=True)
    batches.sampler.generator.manual_seed(1)
    pixels, _, labels = next(iter(batches))
    compare_step(run, names, pixels, labels, device)
    print("Three BF16 updates matched on", len(pixels), "images")


if __name__ == "__main__":
    compare_real_data()
