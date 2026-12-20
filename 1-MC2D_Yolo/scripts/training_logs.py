"""Single-device YOLO26-Pose training instrumentation."""

from copy import deepcopy
import hashlib
import math
import shutil
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.utils.torch_utils import unwrap_model

from experiment import CFG, save_json
from run_log import GPURecorder, append_row

SNAPSHOTS = {1, 2, 3, 5}
POSE_METRIC = "metrics/mAP50-95(P)"
CHANNELS = {
    "rgb": ["R", "G", "B"], "gray1": ["Y(t)"] * 3, "bayer1": ["M(t)"] * 3,
}


def save_inputs(run, batch):
    mode = run.info["format"]
    dt = run.info.get("dt", 1)
    if mode in CHANNELS:
        names = CHANNELS[mode]
    else:
        symbol = {"gray3": "Y", "bayer3": "M"}[mode]
        names = [f"{symbol}(t-{2 * dt})", f"{symbol}(t-{dt})", f"{symbol}(t)"]
    images = batch["img"][:3].detach().cpu().numpy()
    indices = batch["batch_idx"].cpu().numpy().reshape(-1)
    boxes = batch["bboxes"].cpu().numpy()
    points = batch["keypoints"].cpu().numpy()
    for i, img in enumerate(images):
        folder = run.directory / "input_samples" / f"sample_{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "input.npy", img)
        pixels = np.rint(img * 255).clip(0, 255).astype(np.uint8)
        bgr = np.ascontiguousarray(pixels[::-1].transpose(1, 2, 0))
        overlay = bgr.copy()
        h, w = img.shape[1:]
        for (x, y, bw, bh), hand in zip(boxes[indices == i], points[indices == i]):
            lo = (round((x - bw / 2) * w), round((y - bh / 2) * h))
            hi = (round((x + bw / 2) * w), round((y + bh / 2) * h))
            cv2.rectangle(overlay, lo, hi, (0, 255, 0), 2)
            for px, py, visibility in hand:
                if visibility > 0:
                    cv2.circle(overlay, (round(px * w), round(py * h)), 2, (0, 0, 255), -1)
        for filename, data in zip(("combined", "annotation", "ch1", "ch2", "ch3"), (bgr, overlay, *pixels)):
            if not cv2.imwrite(str(folder / f"{filename}.png"), data):
                raise OSError(f"Cannot save {filename} in {folder}")
        equal = np.array_equal(img[0], img[1]) and np.array_equal(img[0], img[2])
        save_json(folder / "stats.json", {
            "source": str(batch["im_file"][i]), "shape_chw": img.shape, "dtype": str(img.dtype),
            "format": mode, "dt": dt, "channels_equal": equal,
            "channels": [dict(name=name, mean=float(c.mean()), std=float(c.std()),
                              min=float(c.min()), max=float(c.max()))
                         for name, c in zip(names, img)],
        })
        if mode in ("gray1", "bayer1") and not equal:
            raise ValueError(f"{mode} requires three identical channels. See {folder}")


def snapshot(model, args, path, epoch):
    """Keep the actual FP32 model including the adapted pose head, before EMA smoothing."""
    raw = deepcopy(unwrap_model(model))
    raw.criterion = None
    raw = raw.cpu().float().eval().to(memory_format=torch.contiguous_format)
    temp = path.with_suffix(".tmp")
    torch.save({"model": raw, "epoch": epoch - 1, "train_args": vars(args)}, temp)
    temp.replace(path)
    if epoch == 0:
        # Checkpoint bytes include paths and run-specific arguments. Hash only
        # the named FP32 parameters so independent runs can compare initial values.
        h = hashlib.sha256()
        for name, param in raw.named_parameters():
            h.update(f"{name}:{tuple(param.shape)}:".encode())
            h.update(param.detach().numpy().tobytes())
        return h.hexdigest()


class Gradients:
    names = ("global", "backbone", "neck", "head", "first_conv", "ch1", "ch2", "ch3")

    def __init__(self, model):
        layers = model.model
        n = len(model.yaml["backbone"])
        self.groups = [list(module.parameters()) for module in (layers[:n], layers[n:-1], layers[-1])]
        self.first = layers[0].conv.weight
        self.steps = []
        self.losses = []
        self.updates = 0

    @torch.no_grad()
    def measure(self):
        # Accumulate only scalar norms on the device. Synchronize once at epoch end.
        norm = torch.linalg.vector_norm
        parts = []
        for group in self.groups:
            grads = [p.grad for p in group if p.grad is not None]
            parts.append(norm(torch.stack(torch._foreach_norm(grads))))
        channels = norm(self.first.grad, dim=(0, 2, 3))
        self.steps.append(torch.stack([norm(torch.stack(parts)), *parts, norm(channels), *channels]))

    def summary(self):
        losses = torch.stack(self.losses).cpu().numpy()
        row = dict(batches=len(losses), step_attempts=len(self.steps), optimizer_steps=int(self.updates),
                   loss_nan=np.isnan(losses).sum(), loss_inf=np.isinf(losses).sum())
        values = torch.stack(self.steps).cpu().numpy() if self.steps else np.empty((0, len(self.names)))
        for name, column in zip(self.names, values.T):
            finite = column[np.isfinite(column)].astype(float)
            row[f"{name}_mean"] = finite.mean() if finite.size else None
            row[f"{name}_std"] = finite.std() if finite.size else None
            row[f"{name}_max"] = finite.max() if finite.size else None
            row[f"{name}_nan"] = np.isnan(column).sum()
            row[f"{name}_inf"] = np.isinf(column).sum()
        return row


class PoseEarlyStopping:
    """Ultralytics persists best_fitness and best_epoch in last.pt for resume."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.patience = trainer.args.patience
        self.min_epochs = CFG["main_early_stopping"]["min_epochs"]
        self.best_fitness = trainer.stopper.best_fitness
        self.best_epoch = trainer.stopper.best_epoch
        self.possible_stop = False
        self.stopped = False

    def __call__(self, epoch, fitness):
        # Keep Ultralytics' combined fitness for best.pt, but stop on Pose alone.
        score = float(self.trainer.metrics[POSE_METRIC])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite validation Pose mAP at epoch {epoch}")
        if not self.best_epoch or score > self.best_fitness:
            self.best_fitness, self.best_epoch = score, epoch
        stop_at = max(self.min_epochs, self.best_epoch + self.patience)
        self.possible_stop = epoch + 1 >= stop_at
        self.stopped = epoch >= stop_at
        if self.stopped:
            print(f"Pose early stop at epoch {epoch}. Best {POSE_METRIC} "
                  f"{self.best_fitness:.5f} at epoch {self.best_epoch}.")
        return self.stopped


class LoggedPoseTrainer(PoseTrainer):
    def __init__(self, *, run, **kwargs):
        self.run = run
        super().__init__(**kwargs)
        if self.save_dir.resolve() != run.directory.resolve():
            raise ValueError(f"Unexpected training directory: {self.save_dir}")
        self.add_callback("on_train_epoch_start", LoggedPoseTrainer.begin_epoch)
        self.add_callback("on_train_batch_end", LoggedPoseTrainer.log_loss)
        self.add_callback("on_train_epoch_end", LoggedPoseTrainer.end_epoch)
        self.add_callback("on_model_save", LoggedPoseTrainer.log_epoch)
        self.sample_pending = not self.resume

    def train(self):
        self.gpu = GPURecorder(self.run, self.device)
        try:
            return super().train()
        finally:
            self.gpu.close()

    def _setup_train(self):
        super()._setup_train()
        if self.run.info["stage"] == "main" and self.args.patience:
            self.stopper = PoseEarlyStopping(self)
            settings = dict(metric=POSE_METRIC, patience=self.stopper.patience,
                            min_epochs=self.stopper.min_epochs, max_epochs=self.epochs)
            if self.resume:
                best = self.run.info.get("best_pose", {})
                if (self.run.info.get("early_stopping") != settings
                        or best.get("epoch") != self.stopper.best_epoch
                        or best.get("map50_95") != self.stopper.best_fitness
                        or not (self.wdir / "best_pose.pt").is_file()):
                    raise ValueError("Resume requires matching run_info.json, best_pose.pt and last.pt")
            self.run.info["early_stopping"] = settings
        self.optimizer.register_step_post_hook(self.count_update)
        self.run.environment(self, self.gpu.info)
        (self.wdir / "checkpoints").mkdir(exist_ok=True)
        if not self.resume:
            self.run.info["initial_parameters_sha256"] = snapshot(
                self.model, self.args, self.wdir / "initial.pt", 0
            )
            self.run.save()

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.sample_pending:
            save_inputs(self.run, batch)
            self.sample_pending = False
        return batch

    def begin_epoch(self):
        self.gradients = Gradients(unwrap_model(self.model))
        self.gpu.phase = (self.epoch + 1, "train")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = perf_counter()

    def log_loss(self):
        self.gradients.losses.append(self.loss.detach())

    def count_update(self, optimizer, args, kwargs):
        # Fused CUDA AdamW receives found_inf and skips inside its kernel. For other
        # optimizers GradScaler skips step() entirely, so the hook never runs.
        overflow = getattr(optimizer, "found_inf", None)
        self.gradients.updates += 1 if overflow is None else (overflow == 0).int()

    def optimizer_step(self):
        # Match Ultralytics 8.4 BaseTrainer.optimizer_step, observing unscaled gradients
        # before clipping. Batch-end callbacks are too late because zero_grad has run.
        self.scaler.unscale_(self.optimizer)
        self.gradients.measure()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def end_epoch(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.train_seconds = perf_counter() - self.started
        self.val_seconds = None
        self.gpu.phase = (self.epoch + 1, "between")

    def validate(self):
        self.gpu.phase = (self.epoch + 1, "val")
        started = perf_counter()
        metrics = super().validate()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.val_seconds = perf_counter() - started
        self.gpu.phase = (self.epoch + 1, "save")
        return metrics

    def log_epoch(self):
        epoch = self.epoch + 1
        common = dict(epoch=epoch, attempt=self.run.number)
        cuda = self.device.type == "cuda"
        append_row(self.run.training / "gradients.csv", {**common, **self.gradients.summary()})
        append_row(self.run.training / "timing.csv", dict(
            **common, train_s=self.train_seconds, val_s=self.val_seconds,
            batch_size=self.train_loader.batch_size, images=len(self.train_loader.dataset),
            peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2**20 if cuda else None,
            peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20 if cuda else None,
        ))
        stopped = isinstance(self.stopper, PoseEarlyStopping) and self.stopper.stopped
        if epoch in SNAPSHOTS or epoch % 10 == 0 or stopped or epoch == self.epochs:
            snapshot(self.model, self.args, self.wdir / "checkpoints" / f"epoch_{epoch:03}.pt", epoch)
        score = float(self.metrics[POSE_METRIC])
        best = self.run.info.get("best_pose")
        if math.isfinite(score) and (best is None or score > best["map50_95"]):
            temp = self.wdir / "best_pose.tmp"
            shutil.copyfile(self.last, temp)
            temp.replace(self.wdir / "best_pose.pt")
            self.run.info["best_pose"] = dict(epoch=epoch, map50_95=score)
        if isinstance(self.stopper, PoseEarlyStopping):
            self.run.attempt["epochs_without_improvement"] = epoch - self.stopper.best_epoch
            if stopped or epoch == self.epochs:
                self.run.attempt["stop_reason"] = "pose_patience" if stopped else "max_epochs"
        self.run.attempt["last_epoch"] = epoch
        self.run.save()
        self.gpu.phase = (epoch, "after_save")
