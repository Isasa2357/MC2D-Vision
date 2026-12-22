"""Use Transformers Trainer for YOLOS updates, scheduling and checkpoint resumption."""
from copy import deepcopy
import math
from pathlib import Path
import time

import cv2
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import EvalLoopOutput

from detection_data import collate
from models.detectors import targets_for
from runs import check, read, save_json


def hf_batch(batch):
    pixels, ids, labels = collate(batch)
    return {"pixel_values": pixels, "image_ids": torch.tensor(ids), "targets": labels}


class Monitor(TrainerCallback):
    def __init__(self, exp):
        self.exp = exp

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.exp.begin(round(state.epoch or 0) + 1)

    def on_evaluate(self, args, state, control, **kwargs):
        exp = self.exp
        if exp.stop_reason(exp.cfg, exp.epoch, exp.best_epoch):
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        self.exp.commit(self.exp.eval_model, checkpoint)


class DetectionTrainer(Trainer):
    def __init__(self, exp, **kwargs):
        self.exp = exp
        super().__init__(**kwargs)
        # YOLOS performs its own matching and box normalization. Labels are ragged.
        self.model_accepts_loss_kwargs = False

    def get_batch_samples(self, *args, **kwargs):
        start = time.monotonic()
        batches = super().get_batch_samples(*args, **kwargs)
        self.exp.wait += time.monotonic() - start
        return batches

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        pixels = inputs["pixel_values"].float().div_(255)
        labels = inputs["targets"]
        ids = inputs["image_ids"].tolist() if self.exp.steps == 0 else ()
        self.exp.inputs(pixels, ids, labels)
        batch = dict(pixel_values=pixels, labels=targets_for(self.exp.run, pixels, labels))
        loss, output = super().compute_loss(model, batch, return_outputs=True)
        self.exp.loss(loss, output.loss_dict)
        return (loss, output) if return_outputs else loss

    def training_step(self, *args, **kwargs):
        self.last_lr = self.optimizer.param_groups[0]["lr"]
        loss = super().training_step(*args, **kwargs)
        self.exp.gradients_before_clip(self.model)
        return loss

    def get_eval_dataloader(self, eval_dataset=None):
        return self.exp.val_loader

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None,
                        ignore_keys=None, metric_key_prefix="eval"):
        exp = self.exp
        # Avoid Accelerate's mixed-precision forward wrapper for common FP32 evaluation.
        exp.eval_model.load_state_dict(self.model.state_dict(), strict=True)
        lr = {"lr/" + role: self.last_lr for role in ("decay", "norm", "bias")}
        scores = exp.evaluate(self.model, exp.eval_model, self.state.global_step, lr)
        return EvalLoopOutput(predictions=None, label_ids=None, num_samples=len(exp.val),
                              metrics={metric_key_prefix + "_map": scores["map"],
                                       metric_key_prefix + "_loss": scores["val/loss"]})


def fit(exp):
    cfg = exp.cfg
    cv2.setNumThreads(1)
    exp.eval_model = deepcopy(exp.model).eval().requires_grad_(False).to(exp.device)
    steps = math.ceil(len(exp.train) / cfg["batch"])
    if exp.resume:
        state = read(exp.resume / "trainer_state.json")
        check(state["global_step"] == len(exp.rows)*steps, "Mismatched Transformers checkpoint")
    args = TrainingArguments(
        output_dir=str(exp.native), use_cpu=not exp.cuda, seed=exp.run.seed, data_seed=exp.run.seed,
        num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["batch"],
        per_device_eval_batch_size=cfg["batch"], gradient_accumulation_steps=1,
        optim="adamw_torch", learning_rate=cfg["lr"], weight_decay=cfg["decay"],
        adam_beta1=cfg["betas"][0], adam_beta2=cfg["betas"][1], max_grad_norm=cfg["clip"],
        lr_scheduler_type=cfg["schedule"], lr_scheduler_kwargs={"min_lr_rate": cfg["lrf"]},
        warmup_steps=steps*cfg["warmup"], bf16=exp.cuda, fp16=False,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=3, save_safetensors=True,
        metric_for_best_model="map", greater_is_better=True, logging_steps=50,
        dataloader_num_workers=exp.args.workers, dataloader_pin_memory=exp.cuda,
        dataloader_persistent_workers=exp.args.workers > 0,
        remove_unused_columns=False, report_to="none", disable_tqdm=True)
    trainer = DetectionTrainer(exp, model=exp.model, args=args, train_dataset=exp.train,
                               eval_dataset=exp.val, data_collator=hf_batch, callbacks=[Monitor(exp)])
    check(trainer.accelerator.num_processes == 1 and trainer.args.n_gpu <= 1, "Single GPU only")
    save_json(exp.run.results / "trainer_args.json", args.to_dict())
    trainer.train(resume_from_checkpoint=str(exp.resume) if exp.resume else None)
