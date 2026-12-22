"""Ultralytics DetectionTrainer with fixed MC2D inputs and common COCO selection."""
import time

import torch
from ultralytics.models.yolo.detect import DetectionTrainer

from detection_data import loader
from models.detectors import targets_for
from runs import check


class MC2DTrainer(DetectionTrainer):
    def __init__(self, exp, overrides):
        self.exp = exp
        super().__init__(overrides=overrides)
        if not exp.resume:
            self.model = exp.model
        self.add_callback("on_train_epoch_start", self.begin)
        self.add_callback("on_train_batch_start", self.start_batch)
        self.add_callback("on_train_batch_end", self.end_batch)
        self.add_callback("on_model_save", self.commit)

    def get_dataset(self):
        names = {c["id"]-1: c["name"] for c in self.exp.classes}
        return dict(names=names, nc=len(names), channels=3, train="train", val="val", test="test")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        exp = self.exp
        if mode == "train":
            check(batch_size == exp.cfg["batch"], "Refusing automatic batch-size changes")
            return loader(exp.train, exp.run, exp.args.workers, exp.device, shuffle=True)
        self.files = {i: str(exp.val.root / name) for i, name in exp.val.entries}
        exp.val.im_files = list(self.files.values())
        return exp.val_loader

    def begin(self, trainer):
        self.exp.begin(self.epoch+1)
        self.train_loader.sampler.generator.manual_seed(self.exp.run.seed+self.epoch+1)
        self.tick = time.monotonic()

    def start_batch(self, trainer):
        self.exp.wait += time.monotonic()-self.tick

    def preprocess_batch(self, batch):
        pixels, ids, labels = batch
        targets = targets_for(self.exp.run, pixels, labels)
        data = super().preprocess_batch(targets)
        self.exp.inputs(data["img"], ids, labels)
        return data

    def optimizer_step(self):
        check(not self.scaler.is_enabled(), "Gradient diagnostics require unscaled backward")
        self.exp.gradients_before_clip(self.model)
        super().optimizer_step()

    def end_batch(self, trainer):
        self.exp.loss(self.loss/self.exp.batch_size, self.loss_items)
        self.tick = time.monotonic()

    def observe(self, output, images, ids, labels):
        batch = targets_for(self.exp.run, images, labels)
        batch.update(im_file=[self.files[i] for i in ids], ori_shape=[images.shape[-2:]]*len(ids),
                     ratio_pad=[((1., 1.), (0., 0.))]*len(ids))
        self.validator.update_metrics(self.validator.postprocess(output.clone()), batch)

    def validate(self):
        exp, net = self.exp, self.ema.ema
        # Share one FP32 forward between Ultralytics metrics and crowd-aware COCO.
        validator = self.validator
        validator.training = True
        validator.device, validator.data = self.device, self.data
        # Mirror DetectionValidator.__call__ on fresh runs and native resume.
        net.end2end = self.args.nms is False
        validator.init_metrics(net)
        net.set_head_attr(max_det=exp.cfg["max_det"])
        lr = {"lr/"+g.get("param_group", str(i)): g["lr"] for i,g in enumerate(self.optimizer.param_groups)}
        lr["lr/decay"], lr["lr/norm"] = lr["lr/weight"], lr["lr/bn"]
        scores = exp.evaluate(self.model, net, self.ema.updates, lr, self.observe)
        native = validator.get_stats()
        native.pop("fitness", None)
        exp.pending.update({"native/"+k: float(v) for k,v in native.items()})
        self.best_fitness = exp.best_map
        return {**native, "coco_map": scores["map"], "val/loss": scores["val/loss"]}, scores["map"]

    def commit(self, trainer):
        self.exp.commit(self.ema.ema, self.last)
        self.stop |= bool(self.exp.finished())

    def final_eval(self):
        # Last and best were already evaluated. Keep optimizer state for native resume.
        pass


def fit(exp):
    cfg = exp.cfg
    args = dict(model=exp.run.yolo_yaml, data=str(exp.run.folder(exp.args.data_root)/"recipe.json"),
                project=str(exp.native.parent), name=exp.native.name, exist_ok=True, pretrained=False,
                device="0" if exp.cuda else "cpu", epochs=cfg["epochs"], batch=cfg["batch"],
                nbs=cfg["batch"], imgsz=max(exp.run.width, exp.run.height), workers=exp.args.workers,
                amp="bf16" if exp.cuda else False, optimizer=cfg["optimizer"], lr0=cfg["lr"], lrf=cfg["lrf"],
                momentum=cfg["betas"][0], weight_decay=cfg["decay"], warmup_epochs=cfg["warmup"],
                warmup_bias_lr=cfg["bias_lr"], cos_lr=True, patience=0, seed=exp.run.seed,
                max_det=cfg["max_det"], conf=cfg["conf"], nms=False, compile=False,
                plots=False, save=True, val=True, close_mosaic=0, multi_scale=0.,
                mosaic=0., mixup=0., copy_paste=0., fliplr=0., flipud=0., hsv_h=0., hsv_s=0.,
                hsv_v=0., translate=0., scale=0., resume=str(exp.resume) if exp.resume else False)
    trainer = MC2DTrainer(exp, args)
    torch.utils.deterministic.fill_uninitialized_memory = not exp.args.no_fill
    trainer.train()
