"""Single-process, single-condition CUDA Graph comparison using the actual YOLO trainer."""
import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
import torch
from ultralytics.engine import trainer as engine
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.torch_utils import unwrap_model
from experiment import CFG, digest, save_json
from run_log import record_run
import train
import training_logs as tl
from verify_dataset import local_dataset_yaml


def fingerprint(data):
    h = sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            t = x.detach().contiguous().reshape(-1).view(torch.uint8)
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(t.cpu().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode())
        h.update(b"\0")
    visit(data)
    return h.hexdigest()


class EndProbe(Exception):
    pass


def benchmark(opts, tmp, output):
    metrics = dict(mode=opts.mode, format=opts.format, seed=opts.seed, torch=torch.__version__,
                   device=torch.cuda.get_device_name(), snapshots={}, epochs=[], capture_s=0,
                   script=digest(Path(__file__)))
    checkpoints = {1, 2, 10, 16, 32, 100, 350, 700, 701}
    rows = []
    original = PoseModel.forward
    graph = None
    active = None
    order = sha256()
    n = 0

    def observe(m, x, *args, **kwargs):
        nonlocal graph
        if m is not active or not m.training or not torch.is_tensor(x):
            return original(m, x, *args, **kwargs)
        assert not args and not kwargs
        if opts.mode == "graph" and len(x) == 64:
            if graph is None:
                from network_graph import NetworkGraph
                torch.cuda.synchronize()
                start = perf_counter()
                graph = NetworkGraph(m, x)
                torch.cuda.synchronize()
                metrics["capture_s"] = perf_counter() - start
            out = graph(x)
        else:
            out = original(m, x)
        if str(n) in metrics["snapshots"]:
            metrics["snapshots"][str(n)]["predictions"] = fingerprint(out)
        return out

    class Probe(tl.LoggedPoseTrainer):
        def _setup_train(self):
            nonlocal active
            super()._setup_train()
            assert self.save_dir.is_relative_to(tmp) and self.wdir.is_relative_to(tmp)
            assert self.batch_size == 64 and not self.args.compile and self.amp and self.accumulate == 1
            assert len(self.train_loader) == 701 and len(self.train_loader.dataset)==44820
            assert self.args.epochs == 100 and self.args.deterministic
            active = unwrap_model(self.model)
            metrics["initial"] = fingerprint(active.state_dict())
            metrics["nb"] = len(self.train_loader)
            self.add_callback("on_train_batch_start", Probe.start)
            self.add_callback("on_train_batch_end", Probe.finish)
            self.add_callback("on_fit_epoch_end", Probe.epoch_done)
            print("SETUP", opts.mode, metrics["initial"], flush=True)

        def start(self):
            nonlocal n
            n += 1
            self.i = (n-1) % 701 + 1
            self.chunk = (self.i - 1)//32
            if self.i % 32 == 1:
                torch.cuda.synchronize()
                self.t0 = perf_counter()
            if self.i in checkpoints or n == opts.steps:
                metrics["snapshots"][str(n)] = {}

        def preprocess_batch(self, batch):
            self.bs = len(batch["img"])
            assert self.bs == (20 if self.i == 701 else 64)
            order.update("\n".join(batch["im_file"]).encode())
            batch = super().preprocess_batch(batch)
            if str(n) in metrics["snapshots"]:
                metrics["snapshots"][str(n)]["data"] = fingerprint({k:batch[k] for k in
                    ("img","keypoints","bboxes","batch_idx","cls")})
            return batch

        def optimizer_step(self):
            snap = metrics["snapshots"].get(str(n))
            if snap is not None:
                snap["scaled_grad"] = fingerprint({k:p.grad for k,p in self.model.named_parameters()})
                def compare_unscaled():
                    snap["grad"] = fingerprint({k:p.grad for k,p in self.model.named_parameters()})
                    return normal()
                normal = self.gradients.measure
                with patch.object(self.gradients, "measure", compare_unscaled):
                    super().optimizer_step()
                opt = self.optimizer.state_dict()
                snap.update(weights=fingerprint(dict(self.model.named_parameters())),
                            buffers=fingerprint(dict(self.model.named_buffers())),
                            adamw=fingerprint(opt), ema=fingerprint(self.ema.ema.state_dict()),
                            scaler=fingerprint(self.scaler.state_dict()),
                            rng=fingerprint([torch.get_rng_state(),torch.cuda.get_rng_state()]))
            else:
                super().optimizer_step()

        def finish(self):
            # Scalar loss logging synchronizes in the same place for both paths.
            values = torch.stack([self.loss.detach(), *self.loss_items.values()]).detach().float().cpu()
            assert values.isfinite().all(), n
            row = dict(step=n,epoch=self.epoch+1,batch=self.bs,loss=values[0].item(),
                       loss_bits=fingerprint(values), scale=self.scaler.get_scale(),
                       lr=self.optimizer.param_groups[0]["lr"], block_s=None)
            rows.append(row)
            if self.i % 32 == 0:
                torch.cuda.synchronize()
                row["block_s"] = perf_counter()-self.t0
            if self.i in (1,10,100,350,700,701) or n%128 == 0:
                print("STEP",n,self.bs, row["loss"], row["scale"], metrics["capture_s"],flush=True)
                report()
            if opts.steps and n >= opts.steps and self.i != 701:
                raise EndProbe

        def epoch_done(self):
            assert self.i == 701
            metrics["epochs"].append(dict(epoch=self.epoch+1, train_s=self.train_seconds,
                val_s=self.val_seconds, val={k:float(v) for k,v in self.metrics.items()},
                updates=int(self.gradients.summary()["optimizer_steps"]),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            print("EPOCH",metrics["epochs"][-1],flush=True)
            report()
            if self.epoch+1 >= opts.epochs or n==opts.steps:
                raise EndProbe

    def report():
        metrics.update(steps=len(rows), order=order.hexdigest(), replay=graph.replays if graph else 0)
        save_json(output.with_suffix(".json"),metrics)
        with output.with_suffix(".csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    weights = ROOT / "weights/yolo26n-pose.pt"
    metrics["source"] = digest(weights)
    data = local_dataset_yaml("main",opts.format)
    name = "probe"
    opts.stage,opts.resume = "main",False
    with ExitStack() as stack:
        # Retain the original comparison schedule even if the main experiment changes.
        stack.enter_context(patch.dict(CFG["stages"]["main"], epochs=100))
        stack.enter_context(patch.dict(CFG["main_early_stopping"], patience=0))
        stack.enter_context(patch.object(tl,"LoggedPoseTrainer",Probe))
        stack.enter_context(patch.object(train,"ROOT",tmp))
        stack.enter_context(patch.object(PoseModel,"forward",observe))
        # Same CUDA stack and model already passed the separate AMP compatibility check.
        stack.enter_context(patch.object(engine,"check_amp",lambda model:True))
        try:
            with record_run(tmp/"results"/name,opts) as run:
                train.train(opts,name,tmp/"weights"/name,weights,run,data)
        except EndProbe:
            assert n == (opts.steps or opts.epochs*701)
            assert opts.mode == "eager" or graph.replays == n-n//701
            metrics["complete"] = True
            report()
        else:
            raise RuntimeError("Probe stopped prematurely")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["eager","graph"])
    p.add_argument("--format",default="rgb",choices=CFG["representations"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--steps",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    target=args.out.resolve()
    if target.with_suffix(".json").exists() or target.with_suffix(".csv").exists():
        p.error("Choose an unused result name")
    target.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(prefix="mc2d-graph-") as work:
        benchmark(args,Path(work),target)
