"""WSL2 RGB training throughput. Each condition runs in a fresh process, never saves weights."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
RUN = "main_rgb_seed0"
CASES = {
    "C": (16, False), "D": (64, False), "E": (64, "default"),
    "F": (64, "reduce-overhead"), "G": (64, "max-autotune"),
    "H": (64, "max-autotune-no-cudagraphs"),
}


def prepare(tmp, batch, mode):
    import numpy as np
    import torch
    import yaml
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.engine import trainer
    from ultralytics.models.yolo.pose import PoseTrainer
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import unwrap_model
    from experiment import DATA
    from verify_dataset import local_dataset_yaml

    class Probe(PoseTrainer):
        def get_dataloader(self, dataset_path, batch_size, rank, mode):
            workers = self.args.workers
            if mode == "val":
                self.args.workers = 0
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    def cached_files(dataset, paths):
        # Use the locally generated label cache read-only, translating Windows paths in RAM.
        folders = {Path(p).name: Path(p) for p in paths}
        base = next(iter(folders.values())).parent
        cache = DATA / "rgb/labels" / base.name / (min(folders)+".cache")
        labels = np.load(cache, allow_pickle=True).item()["labels"]
        assert len(labels) == len(folders)*498
        for label in labels:
            old = PureWindowsPath(label["im_file"])
            label["im_file"] = str(folders[old.parent.name] / old.name)
        dataset.bench_labels = labels
        return [label["im_file"] for label in labels]

    source = ROOT / "results" / RUN
    weights = ROOT / "weights" / RUN
    args = yaml.safe_load((source/"args.yaml").read_text(encoding="utf-8"))
    assert torch.cuda.is_available() and args["amp"] and args["workers"] == 8
    _, state = load_checkpoint(str(weights/"last.pt"))
    assert state["epoch"] == 1 and state["optimizer"] is not None
    args.update(data=str(local_dataset_yaml("main","rgb")), project=tmp, name="timing",
                save_dir=str(Path(tmp)/"timing"), device="0", save=False, plots=False,
                batch=batch, compile=mode, resume=False, model=str(weights/"checkpoints/epoch_002.pt"))
    t = Probe(overrides=args)
    assert t.save_dir.resolve().is_relative_to(Path(tmp))
    with (patch.object(YOLODataset,"get_img_files",cached_files),
          patch.object(YOLODataset,"get_labels",lambda d:d.bench_labels),
          patch.object(trainer,"check_amp",lambda model:True)):
        t._setup_train()
    t._load_checkpoint_state(state)
    # WSL's Ultralytics default is channels_last. Windows saved AdamW moments
    # in contiguous NCHW. Fused AdamW requires matching parameter/state layouts.
    converted = 0
    for param, buffers in t.optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq","max_exp_avg_sq"):
            value = buffers.get(key)
            if value is not None and value.stride() != param.stride():
                aligned = torch.empty_like(param, dtype=value.dtype).copy_(value)
                buffers[key] = aligned
                converted += 1
    print("AdamW buffers aligned in memory:", converted, flush=True)
    t._model_train()
    model = unwrap_model(t.model)
    if mode and model is t.model:
        raise RuntimeError("Ultralytics fell back to eager execution")
    model.criterion = model.init_criterion()
    for _ in range(2):
        model.criterion.update()
    assert t.train_loader.num_workers == 8 and t.accumulate == 64 // batch
    return t, model


def benchmark(case, out, tmp):
    import torch
    import ultralytics
    import triton
    import numpy as np
    from training_logs import Gradients
    from ultralytics.utils.torch_utils import unwrap_model
    from torch._dynamo.utils import counters

    bs, mode = CASES[case]
    t0 = perf_counter()
    t, model = prepare(tmp, bs, mode)
    loader = iter(t.train_loader)
    opt, scaler = t.optimizer, t.scaler
    opt.zero_grad()
    grads = Gradients(model)
    updates = []
    def count_update(optimizer, args, kwargs):
        found = getattr(optimizer, "found_inf", None)
        updates.append(found.detach().clone() if found is not None else torch.zeros((),device=t.device))
    opt.register_step_post_hook(count_update)
    rows = []
    names = hashlib.sha256()
    avg = None
    warm = 1024//bs
    window = 2048//bs
    total = warm + 3*window
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    startup = perf_counter()-t0
    print(f"READY {case} batch={bs} mode={mode} setup={startup:.2f}s steps={total}",flush=True)
    losses = []
    for i in range(total):
        if i == warm:
            torch.cuda.synchronize()
            cold_peak = torch.cuda.max_memory_allocated()/2**20
            torch.cuda.reset_peak_memory_stats()
            print(f"WARM {case} first batch={rows[0]['ms']/1000:.3f}s total={sum(r['ms'] for r in rows)/1000:.3f}s",flush=True)
        start = perf_counter()
        raw = next(loader)
        loaded = perf_counter()
        for file in raw["im_file"]:
            names.update(file.encode())
        batch = t.preprocess_batch(raw)
        with torch.amp.autocast("cuda",enabled=t.amp):
            if mode:
                preds = t.model(batch["img"])
                loss_items, items = model.loss(batch,preds)
            else:
                loss_items, items = t.model(batch)
            loss = loss_items.sum()
            avg = items if avg is None else {k:(avg[k]*i+v)/(i+1) for k,v in items.items()}
        scaler.scale(loss).backward()
        if (i+1) % t.accumulate == 0:
            scaler.unscale_(opt)
            grads.measure()
            torch.nn.utils.clip_grad_norm_(t.model.parameters(),max_norm=10.)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            t.ema.update(t.model)
        _ = ("%11.4g"*len(avg)) % tuple(avg.values())
        losses.append(loss.detach())
        if mode:
            del preds
        del batch, raw, items, loss_items, loss
        if (i+1)==warm or (i+1-warm)%window==0 or i==0:
            torch.cuda.synchronize()
        rows.append(dict(step=i+1, block=0 if i<warm else 1+(i-warm)//window,
                         ms=(perf_counter()-start)*1000, wait_ms=(loaded-start)*1000))
        if i==0 or (i+1>warm and (i+1-warm)%window==0):
            print(f"STEP {i+1} last={rows[-1]['ms']:.2f}ms",flush=True)
    peak = torch.cuda.max_memory_allocated()/2**20
    reserved = torch.cuda.max_memory_reserved()/2**20
    loss_vals = torch.stack(losses).cpu().tolist()
    for row, value in zip(rows,loss_vals):
        row["loss"] = value
    with (out/f"{case}.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    steady = rows[warm:]
    ms = statistics.mean(r["ms"] for r in steady)
    update_flags = torch.stack(updates).cpu().flatten().tolist()
    norms = torch.stack(grads.steps).cpu().numpy()[:,0]
    stats = dict(case=case,batch=bs,mode=mode,accumulation=t.accumulate,setup_s=startup,
                 first_batch_s=rows[0]["ms"]/1000,first_compute_s=(rows[0]["ms"]-rows[0]["wait_ms"])/1000,
                 warm_s=sum(r["ms"] for r in rows[:warm])/1000,
                 warm_steps=warm,steady_steps=len(steady),images_s=1000*bs/ms,ms=ms,
                 blocks_images_s=[2048000/sum(r["ms"] for r in rows if r["block"]==b) for b in (1,2,3)],
                 data_wait_ms=statistics.mean(r["wait_ms"] for r in steady),
                 peak_mib=peak,reserved_mib=reserved,cold_peak_mib=cold_peak,
                 loss_finite=bool(np.isfinite(loss_vals).all()),initial_loss=loss_vals[0],last_loss=loss_vals[-1],
                 steady_grad_nonfinite=int((~np.isfinite(norms[16:])).sum()),
                 updates=len(update_flags)-sum(update_flags),steady_updates=sum(x==0 for x in update_flags[16:]),
                 scale=scaler.get_scale(),order_sha256=names.hexdigest(),
                 torch=torch.__version__,ultralytics=ultralytics.__version__,triton=triton.__version__,
                 device=torch.cuda.get_device_name(),channels_last=unwrap_model(t.model).model[0].conv.weight.is_contiguous(
                     memory_format=torch.channels_last),counters={k:dict(v) for k,v in counters.items()
                     if k in ("frames","stats","inductor","graph_break","aot_autograd")})
    (out/f"{case}.json").write_text(json.dumps(stats,indent=2,default=str),encoding="utf-8")
    print(f"DONE {case} {stats['images_s']:.2f} images/s",flush=True)
    t.train_loader.close()


def sample_gpu(child, case, out):
    """Sample device-wide NVML counters independently from the timed Python process."""
    from datetime import datetime, timezone
    import pynvml as nv
    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByIndex(0)
        with (out/"gpu.csv").open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            if not file.tell():
                writer.writerow(["utc","case","phase","util_device_pct","device_mem_mib","power_w"])
            while child.poll() is None:
                text = (out/f"{case}.log").read_text(encoding="utf-8",errors="replace")
                phase = "done" if "DONE " in text else "steady" if "WARM " in text else "start"
                writer.writerow([datetime.now(timezone.utc).isoformat(), case, phase,
                                 nv.nvmlDeviceGetUtilizationRates(device).gpu,
                                 round(nv.nvmlDeviceGetMemoryInfo(device).used/2**20),
                                 nv.nvmlDeviceGetPowerUsage(device)/1000])
                file.flush()
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"wsl_compile")
    parser.add_argument("--cases",default="DEFGHC")
    parser.add_argument("--child", choices=CASES)
    parser.add_argument("--sample-gpu",action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    if args.child:
        with TemporaryDirectory() as tmp:
            benchmark(args.child,out,tmp)
        return
    failed = []
    for case in args.cases:
        if case not in CASES:
            parser.error("unknown case")
        if (out/f"{case}.json").exists():
            continue
        print("START",case,flush=True)
        with TemporaryDirectory() as cache, (out/f"{case}.log").open("w",encoding="utf-8") as log:
            env = dict(os.environ, YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                       TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",TRITON_CACHE_DIR=cache+"/triton",
                       TORCHINDUCTOR_COMPILE_THREADS="4",TORCH_LOGS="perf_hints,recompiles")
            cmd = [sys.executable,"-B","-u",__file__,"--out",str(out),"--child",case]
            with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env) as r:
                if args.sample_gpu:
                    sample_gpu(r,case,out)
                r.wait()
        if r.returncode:
            failed.append(case)
        print("EXIT",case,r.returncode,flush=True)
    if failed:
        sys.exit("failed: "+str(failed))


if __name__ == "__main__":
    main()
