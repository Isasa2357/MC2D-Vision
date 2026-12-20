"""Offline, disposable microbenchmarks of the interrupted RGB run. Never call train()."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"


def setup(tmp, run, test):
    import torch
    import yaml
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.engine import trainer
    from ultralytics.nn.tasks import load_checkpoint
    from verify_dataset import local_dataset_yaml

    class ProfileTrainer(PoseTrainer):
        def get_dataloader(self, dataset_path, batch_size, rank, mode):
            if mode == "val":  # read validation metadata without launching 16 extra workers
                self.args.workers = 0
                val = super().get_dataloader(dataset_path, batch_size, rank, mode)
                self.args.workers = args["workers"]
                return val
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

    source = ROOT / "results" / run
    info = json.loads((source / "run_info.json").read_text(encoding="utf-8"))
    args = yaml.safe_load((source / "args.yaml").read_text(encoding="utf-8"))
    args["data"] = str(local_dataset_yaml(info["stage"], info["format"]))
    weights = ROOT / "weights" / run
    assert torch.cuda.is_available() and args["batch"] == 16
    last = weights / "last.pt"
    _, state = load_checkpoint(str(last))
    epoch = state["epoch"] + 1
    raw = weights / "checkpoints" / f"epoch_{epoch:03d}.pt"
    assert raw.is_file()
    args.update(project=tmp, name="probe", save_dir=str(Path(tmp) / "probe"),
                model=str(raw), resume=False, save=False, plots=False, device="0")
    if test == "controls":
        args["workers"] = 0
    if test == "real64":
        args["batch"] = 64
    t = ProfileTrainer(overrides=args)
    assert t.save_dir.resolve().is_relative_to(Path(tmp).resolve())
    # The recorded run already passed check_amp. Do not download a check model.
    assert json.loads((source / "environment.json").read_text(encoding="utf-8"))["amp"]
    trainer.check_amp = lambda model: True
    t._setup_train()
    t._load_checkpoint_state(state)
    t._model_train()
    t.model.criterion = t.model.init_criterion()
    for _ in range(epoch):
        t.model.criterion.update()
    print("loaded", epoch, t.train_loader.num_workers, torch.cuda.get_device_name(),
          "AMP", t.amp, "scale", t.scaler.get_scale(), "lr", t.optimizer.param_groups[0]["lr"])
    return t


def measure(t, loader, mode, n, accumulation=3, grad=True, events=False, trace=False, warm=6, render=True):
    import torch
    from training_logs import Gradients
    from contextlib import nullcontext

    stages = ["wait", "transfer", "forward", "loss", "backward", "unscale", "grad", "step", "ema", "report"]
    dev = torch.cuda
    opt, scaler = t.optimizer, t.scaler
    gradients = Gradients(t.model)
    opt.zero_grad()
    avt = None
    rows = []
    count = warm + n
    marks = [[dev.Event(enable_timing=True) for _ in range(len(stages)+1)] for _ in range(count)] if events else []
    def scope(name):
        return torch.profiler.record_function("section_" + name) if trace else nullcontext()
    for i in range(count):
        if i == warm:
            dev.synchronize()
            dev.reset_peak_memory_stats()
            start = perf_counter()
        times = []
        def mark():
            if events:
                marks[i][len(times)].record()
            times.append(perf_counter())
        mark()
        with scope("wait"):
            raw = next(loader)
        mark()
        with scope("transfer"):
            batch = t.preprocess_batch(dict(raw))
        mark()
        with torch.amp.autocast("cuda", enabled=t.amp):
            with scope("forward"):
                preds = t.model(batch["img"])
            mark()
            with scope("loss"):
                losses, items = t.model.loss(batch, preds)
                loss = losses.sum()
                avt = items if avt is None else {k:(avt[k]*i+v)/(i+1) for k,v in items.items()}
        mark()
        with scope("backward"):
            scaler.scale(loss).backward()
        mark()
        update = (i+1) % accumulation == 0
        with scope("unscale"):
            if update:
                scaler.unscale_(opt)
        mark()
        with scope("grad"):
            if update and grad:
                gradients.measure()
        mark()
        with scope("step"):
            if update:
                torch.nn.utils.clip_grad_norm_(t.model.parameters(), max_norm=10.)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        mark()
        with scope("ema"):
            if update:
                t.ema.update(t.model)
        mark()
        with scope("report"):
            # Ultralytics renders each of the CUDA loss scalars every batch.
            if render:
                _ = ("%11.4g"*len(avt)) % tuple(avt.values())
            gradients.losses.append(loss.detach())
            del preds, loss, items, losses, raw
        mark()
        if i >= warm:
            rows.append(dict(index=i-warm, update=int(update),
                             **{k:1000*(b-a) for k,a,b in zip(stages,times,times[1:])}))
    dev.synchronize()
    ms = (perf_counter()-start)*1000/n
    if events:
        for row, ticks in zip(rows,marks[warm:]):
            for k,a,b in zip(stages,ticks,ticks[1:]):
                row["stream_"+k]=a.elapsed_time(b)
    with (HERE / (mode+".csv")).open("w", encoding="utf-8", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    avg = {k:round(sum(r[k] for r in rows)/n,3) for k in rows[0] if k not in ("index","update")}
    size = batch["img"].shape[0]
    result = dict(mode=mode,batch=size,n=n,accumulate=accumulation,ms=round(ms,3),
                  images_s=round(size*1000/ms,2),peak_mib=round(dev.max_memory_allocated()/2**20),
                  scale=scaler.get_scale(),host_and_stream_ms=avg)
    print(json.dumps(result),flush=True)
    (HERE / (mode+".json")).write_text(json.dumps(result,indent=2),encoding="utf-8")


def isolated_network(t, raw):
    """Replay network only with the same input and real gradient at every branch output."""
    import torch
    batch = t.preprocess_batch(dict(raw))
    model = t.model
    def outputs(p):
        return tuple(branch[k] for branch in p.values() for k in ("boxes","scores","kpts","kpts_sigma"))
    with torch.amp.autocast("cuda"):
        p = model(batch["img"])
        loss = model.loss(batch, p)[0].sum()
    seeds = torch.autograd.grad(t.scaler.scale(loss), outputs(p))
    del p, loss

    def network():
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            pred = model(batch["img"])
        torch.autograd.backward(outputs(pred), seeds)

    def time_group(fn, repeats):
        torch.cuda.synchronize()
        begin = perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return (perf_counter()-begin)*1000/repeats

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        time_group(network, 6)
        eager = time_group(network, 24)
        reference = model.model[0].conv.weight.grad.clone()
        graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph, stream=stream):
            network()
        time_group(graph.replay, 5)
        replay = time_group(graph.replay, 24)
        check = torch.allclose(reference, model.model[0].conv.weight.grad, atol=1e-4, rtol=1e-4)
        repeat = time_group(network, 24)
    summary = dict(eager_ms=eager, replay_ms=replay, eager_repeat_ms=repeat, first_grad_close=check)
    print(summary,flush=True)
    (HERE/"network.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


def controls(t, loader):
    import torch
    import itertools

    def merge(batches):
        all_keys = ("img", "batch_idx", "cls", "bboxes", "keypoints")
        return {k: torch.cat([b[k] + 16*i if k=="batch_idx" else b[k]
                              for i,b in enumerate(batches)]).to(t.device) for k in all_keys}
    samples = [next(loader) for _ in range(8)]
    sets = {s:[merge(samples[i:i+s]) for i in range(0,8,s)] for s in [1,2,4]}
    for scale, mode in [(1,"bs16"), (2,"bs32"), (4,"bs64"), (1,"bs16_repeat")]:
        measure(t, itertools.cycle(sets[scale]), mode, 32, accumulation=4//scale, warm=8)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    measure(t, itertools.cycle(sets[1]), "non_deterministic", 32, accumulation=4, warm=8)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    isolated_network(t, sets[1][0])


def main():
    import torch
    import itertools

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="main_rgb_seed0")
    parser.add_argument("--test", default="standard", choices=["standard","controls","real64","trace"])
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        t = setup(tmp, args.run, args.test)
        loader = iter(t.train_loader)
        if args.test == "real64":
            measure(t,loader,"real64",40,accumulation=1,warm=16)
            measure(t,loader,"real64_events",24,accumulation=1,events=True)
            measure(t,loader,"real64_no_progress",32,accumulation=1,render=False)
            measure(t,loader,"real64_repeat",32,accumulation=1)
            t.train_loader.close()
            return
        if args.test == "controls":
            controls(t,loader)
            return
        measure(t, loader, "warm_"+args.test, 6, warm=18)
        if args.test == "standard":
            measure(t, loader, "baseline", 75, warm=3)
            measure(t, loader, "events", 48, events=True)
            measure(t, loader, "no_grad_log", 60, grad=False)
            cached = [{k: v.to(t.device) if isinstance(v,torch.Tensor) else v for k,v in next(loader).items()}
                      for _ in range(6)]
            measure(t, itertools.cycle(cached), "gpu_resident", 60)
            measure(t, loader, "repeat", 60)
        if args.test in ("trace","standard"):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                measure(t, loader, "profiled", 3, trace=True, warm=0)
            prof.export_chrome_trace(str(HERE / "trace.json"))
        t.train_loader.close()


if __name__ == "__main__":
    main()
