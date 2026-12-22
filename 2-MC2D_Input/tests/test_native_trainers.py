"""CPU-only checks of native updates, including pre-clipping observations."""
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from models.detectors import build
from native_log import Experiment
from runs import Run


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(7)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name

    def observer(self, run):
        exp = object.__new__(Experiment)
        exp.run = run
        exp.sums, exp.norms, exp.gradients = {}, [], []
        exp.seen = exp.steps = exp.wait = 0
        exp.inputs = lambda x, ids, labels: setattr(exp, "batch_size", len(x))
        return exp

    def test_transformers_updates(self):
        # Keep CPU reductions reproducible for the exact comparison of both trainers.
        torch.set_num_threads(1)
        from transformers import Trainer, TrainingArguments
        from hf_trainer import DetectionTrainer, hf_batch
        run = Run("motsynth", "yolos-tiny", "rgb", 0, 64)
        exp = self.observer(run)
        net = build(run, ["person"])
        self.assertTrue(net.vit.embeddings.detection_tokens.std() > 0)
        cfg = run.settings
        self.assertEqual((cfg["bias_lr"], cfg["lr"], cfg["clip"]), (0., 1e-4, .1))
        data = [(torch.randint(256, (64,64,3), dtype=torch.uint8), i,
                 torch.tensor([[0.,.4,.6,.3,.4]]) if i % 2 else torch.empty(0,5)) for i in range(4)]

        def plain(batch):
            pixels = torch.stack([x for x,_,_ in batch]).permute(0,3,1,2)
            labels = [{"boxes": y[:,1:], "class_labels": y[:,0].long()} for _,_,y in batch]
            return {"pixel_values":pixels.float()/255, "labels":labels}

        args = TrainingArguments(output_dir=self.path, use_cpu=True, per_device_train_batch_size=2,
            num_train_epochs=1, learning_rate=cfg["lr"], weight_decay=cfg["decay"],
            optim="adamw_torch", max_grad_norm=cfg["clip"], save_strategy="no", report_to="none",
            disable_tqdm=True, remove_unused_columns=False, dataloader_pin_memory=False)
        ref = Trainer(model=deepcopy(net), args=args, train_dataset=data, data_collator=plain)
        ref.model_accepts_loss_kwargs = False
        ref.train()
        trial = DetectionTrainer(exp, model=net, args=args, train_dataset=data, data_collator=hf_batch)
        trial.train()
        self.assertEqual((exp.seen, exp.steps, len(exp.norms)), (4,2,2))
        self.assertTrue(max(exp.norms) > cfg["clip"])
        torch.testing.assert_close(net.state_dict(), ref.model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(trial.optimizer.state_dict(), ref.optimizer.state_dict(), rtol=0, atol=0)

    def test_yolo_scales(self):
        from diagnostics import input_layer
        from models.detectors import targets_for, criterion, predict
        for name, width in (("yolo26n", 16), ("yolo26s", 32), ("yolo26m", 64)):
            with self.subTest(model=name):
                run = Run("motsynth", name, "bayer3", 0, 64)
                net = build(run, ["person"])
                stem = input_layer(net, run)
                self.assertEqual(tuple(stem.shape), (width, 3, 3, 3))
                self.assertTrue(net.end2end)
                x = torch.rand(2, 3, 64, 64)
                labels = [torch.tensor([[0., .4, .6, .3, .4]]), torch.empty(0, 5)]
                batch = targets_for(run, x, labels)
                self.assertIs(batch["img"], x)
                loss, _ = net(batch)
                loss.sum().backward()
                self.assertTrue(torch.isfinite(stem.grad).all())
                net.eval()
                criterion(net, run, 2)
                losses = {}
                with torch.inference_mode():
                    outputs = predict(net, run, x, labels, losses)
                self.assertEqual(outputs.shape[::2], (2, 6))
                self.assertTrue(torch.isfinite(losses["loss"]))

    def test_ultralytics_gradient_observer(self):
        from ultralytics.models.yolo.detect import DetectionTrainer
        from ultra_trainer import MC2DTrainer
        from ultralytics.utils.torch_utils import ModelEMA
        run = Run("motsynth","yolo26n","rgb",0,64)
        model = build(run, ["person"])
        exp = self.observer(run)
        trainers = []
        for cls in (DetectionTrainer, MC2DTrainer):
            trainer = object.__new__(cls)
            trainer.model = deepcopy(model)
            trainer.exp = exp
            trainer.device = torch.device("cpu")
            trainer.ema = ModelEMA(trainer.model)
            trainer.scaler = torch.amp.GradScaler("cpu", enabled=False)
            trainer.optimizer = torch.optim.AdamW(trainer.model.parameters())
            trainers.append(trainer)
        for _ in range(2):
            for params in zip(*(t.model.parameters() for t in trainers), strict=True):
                g = torch.randn_like(params[0])
                for p in params:
                    p.grad = g.clone()
            for trainer in trainers:
                trainer.optimizer_step()
        self.assertEqual(len(exp.norms),2)
        self.assertTrue(min(exp.norms) > 10)
        for attr in ("model","optimizer"):
            a,b = [getattr(t,attr).state_dict() for t in trainers]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        a,b = [t.ema.ema.state_dict() for t in trainers]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
