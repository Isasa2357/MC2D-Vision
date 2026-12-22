"""MC2D monitoring and common COCO evaluation, independent of weight updates."""
import math
import time

import torch
from faster_coco_eval import COCO

from detection_data import dataset, Images, loader
from diagnostics import channels, input_layer, samples, summarize
from metrics import detect, metrics, precision_recall
from models.detectors import criterion
from runs import check, digest, read, save_json
from train import now, save_csv, save_weights


class Experiment:
    def __init__(self, run, args, info, manifest, classes, initialize, stop_reason):
        self.run, self.args, self.info = run, args, info
        self.classes, self.cfg, self.stop_reason = classes, run.settings, stop_reason
        self.device = torch.device(args.device)
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.set_device(self.device)
            check(torch.cuda.is_bf16_supported(), "BF16 is required on CUDA")
        self.model, initial_hash = initialize(run, classes)
        check(info.get("initial_sha256", initial_hash) == initial_hash, "Changed initial weights")
        self.initial = input_layer(self.model, run).detach().cpu().clone()
        self.identity = dict(run=run.record, settings=self.cfg, classes=classes, initial=initial_hash,
                             manifest=info["manifest"], code=info["code"])
        info.update(initial_sha256=initial_hash, initial_verified=True,
                    parameters=sum(p.numel() for p in self.model.parameters()))
        info["attempts"][-1].update(device=str(self.device), torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(self.device) if self.cuda else None,
            cuda=torch.version.cuda, precision="bf16" if self.cuda else "fp32")
        self.native = run.weights / "native"
        self.native.mkdir(exist_ok=True, parents=True)
        self.rows = []
        self.resume = None
        self.best_epoch, self.best_map = 0, -1.
        if info.get("epoch"):
            check(info["attempts"][-1]["fill_uninitialized_memory"] ==
                  info["attempts"][0]["fill_uninitialized_memory"], "Changed --no-fill setting")
            self.resume = self.native / info["checkpoint"]
            check(self.resume.exists(), f"Missing framework checkpoint: {self.resume}")
            self.rows = read(run.results / "history.json")
            self.best_epoch, self.best_map = info["best_epoch"], info["best_map"]
            check(len(self.rows) == info["epoch"] == self.rows[-1]["epoch"], "History mismatch")
            check(digest(run.weights / "best.pt") == info["best_sha256"], "Changed best weights")
        base = run.folder(args.data_root)
        self.train, subset = dataset(run, base, manifest, classes, "train", diagnostics=True)
        self.val, truth = dataset(run, base, manifest, classes, "val", diagnostics=True)
        probe = Images(base, run, "train", subset["images"], {})
        self.probe_loader = loader(probe, run, min(args.workers, 2), self.device)
        self.val_loader = loader(self.val, run, min(args.workers, 4), self.device)
        self.probe_gt, self.gt = COCO(subset), COCO(truth)
        save_json(run.results / "train_probe.json", [i for i, _ in probe.entries])
        save_json(run.results / "counts.json", {"train": len(self.train), "val": len(self.val)})
        save_json(run.info, info)
        self.pending = None

    def finished(self):
        return self.stop_reason(self.cfg, len(self.rows), self.best_epoch)

    def begin(self, epoch):
        check(epoch == len(self.rows) + 1, f"Unexpected epoch {epoch}")
        self.epoch, self.start_utc = epoch, now()
        self.start = time.monotonic()
        self.sums, self.gradients, self.norms = {}, [], []
        self.seen = self.steps = 0
        self.wait = 0.
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def inputs(self, images, ids, labels):
        check(tuple(images.shape[1:]) == (3, self.run.height, self.run.width), "Resized tensor")
        if self.steps == 0:
            if self.epoch == 1:
                # Compare actual Trainer input against independently reloaded PNGs.
                index = {image_id: i for i, (image_id, _) in enumerate(self.train.entries)}
                for image_id, image in zip(ids[:3], images[:3]):
                    original = self.train[index[image_id]][0].permute(2, 0, 1)
                    torch.testing.assert_close(image.cpu(), original.float()/255, rtol=0, atol=1e-7)
                self.info["input_verified"] = True
            samples(self.run, self.epoch, images, ids, labels, self.train.entries)
        self.batch_size = len(images)

    def loss(self, loss, parts):
        n = self.batch_size
        for k, v in dict(parts, loss=loss).items():
            self.sums[k] = self.sums.get(k, 0.) + v.detach().float().reshape(()) * n
        self.seen += n
        self.steps += 1

    def gradients_before_clip(self, model):
        # Single GPU, one unscaled BF16/FP32 backward per step. No in-place operations.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.norms.append(torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).detach())
        self.gradients.append(channels(input_layer(model, self.run).grad).norm(dim=1).detach())

    def evaluate(self, raw, evaluated, updates, lr, observer=None):
        run = self.run
        check(self.seen == len(self.train) and self.steps == len(self.norms),
              f"Unexpected sample/update counts: {self.seen}, {self.steps}, {len(self.norms)}")
        stats = {"train/" + k: float(v) / self.seen for k, v in self.sums.items()}
        check(all(math.isfinite(v) for v in stats.values()), "Non-finite losses")
        stats.update(summarize(run, self.epoch, input_layer(raw, run), self.initial,
                               self.gradients, self.norms))
        n = torch.stack(self.norms)
        stats["train/grad_norm"] = float((n[:-1].sum()*self.cfg["batch"] + n[-1]*self.batch_size)/self.seen)
        train_s = time.monotonic() - self.start
        started = time.monotonic()
        losses = {}
        criterion(evaluated, run, self.epoch)
        predictions = detect(evaluated, run, self.val_loader, self.device, losses=losses, observer=observer)
        inferred = time.monotonic()
        scores = metrics(self.gt, predictions) | precision_recall(self.gt, predictions) | losses
        del predictions
        end = time.monotonic()
        probe = metrics(self.probe_gt, detect(evaluated, run, self.probe_loader, self.device))["map"]
        check(math.isfinite(scores["map"]), "Non-finite validation AP")
        self.pending = dict(epoch=self.epoch, **stats, **scores, **lr, updates=updates,
            train_s=train_s, images_s=self.seen/train_s, data_wait_s=self.wait,
            train_images=self.seen, train_batches=self.steps, val_s=end-started,
            start_utc=self.start_utc, end_utc=now(), train_probe_map=probe,
            probe_s=time.monotonic()-end, val_forward_loss_s=inferred-started,
            val_metrics_s=end-inferred, reserved_mib=torch.cuda.max_memory_reserved()/2**20 if self.cuda else 0,
            peak_mib=torch.cuda.max_memory_allocated()/2**20 if self.cuda else 0)
        if scores["map"] > self.best_map:
            self.best_epoch, self.best_map = self.epoch, scores["map"]
        return scores

    def commit(self, evaluated, checkpoint):
        run = self.run
        check(self.pending is not None and checkpoint.exists(), "No validation or checkpoint")
        row = self.pending
        self.rows.append(row)
        self.pending = None
        export = dict(identity=self.identity, epoch=self.epoch, best_map=self.best_map,
                      model=evaluated.state_dict(), eval_weights=self.cfg["eval_weights"])
        save_weights(run.weights / "last.pt", export)
        if self.best_epoch == self.epoch:
            save_weights(run.weights / "best.pt", export)
            self.info["best_sha256"] = digest(run.weights / "best.pt")
        save_csv(run, self.rows)
        save_json(run.results / "history.json", self.rows)
        self.info.update(epoch=self.epoch, best_epoch=self.best_epoch, best_map=self.best_map,
                         checkpoint=str(checkpoint.relative_to(self.native)))
        save_json(run.info, self.info)
        print(f"epoch={self.epoch} train probe mAP={row['train_probe_map']:.5f} "
              f"val loss={row['val/loss']:.4g} P={row['precision']:.4f} R={row['recall']:.4f} "
              f"AP50={row['ap50']:.5f} val mAP50-95={row['map']:.5f} "
              f"best={self.best_map:.5f} @{self.best_epoch} "
              f"train={row['train_s']:.1f}s val={row['val_s']:.1f}s", flush=True)

    def complete(self):
        check(self.finished(), "Trainer exited before the configured stop")
        self.info["stop_reason"] = self.finished()
        self.info["hashes"] = {p.name: digest(p) for p in (
            self.run.weights/"last.pt", self.run.weights/"best.pt", self.run.results/"results.csv")}
