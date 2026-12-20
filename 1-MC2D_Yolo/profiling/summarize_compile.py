"""Verify consistency and aggregate the WSL compile comparison, including startup."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmark_compile import CASES, HERE


def summarize(out, require_all=True):
    measured = {}
    for name, (batch, mode) in CASES.items():
        path = out / f"{name}.json"
        if not require_all and not path.exists():
            continue
        j = json.loads(path.read_text(encoding="utf-8"))
        assert (batch,mode) == (j["batch"], j["mode"])
        with (out / f"{name}.csv").open(encoding="utf-8") as f:
            steps = list(csv.DictReader(f))
        times = [float(r["ms"]) for r in steps if int(r["block"])]
        assert len(times) * batch == 6144 and j["warm_steps"] * batch == 1024
        assert all(sum(int(r["block"]) == b for r in steps)*batch == 2048 for b in (1,2,3))
        assert abs(mean(times)-j["ms"]) < 1e-6
        assert batch * j["accumulation"] == 64
        measured[name] = j
    base = measured["D"]
    samples = []
    if (out/"gpu.csv").exists():
        with (out/"gpu.csv").open(encoding="utf-8") as f:
            samples = list(csv.DictReader(f))
    rows = []
    for name, j in measured.items():
        assert j["order_sha256"] == base["order_sha256"], f"Input order mismatch in {name}"
        counters = j["counters"]
        graphs = counters.get("stats",{}).get("unique_graphs",0)
        if j["mode"] and graphs == 0:
            raise ValueError(f"No compiled graph recorded for {name}")
        util = [int(r["util_device_pct"]) for r in samples if r["case"] == name and r["phase"] == "steady"]
        speed = j["images_s"]
        valid = j["loss_finite"] and j["steady_updates"] == 96 and not j["steady_grad_nonfinite"]
        # Estimate the first crossover after 1024 images using measured startup + warm-up.
        head = j["setup_s"] + j["warm_s"] - base["setup_s"] - base["warm_s"]
        saved = 1/base["images_s"] - 1/speed
        recovery = 1024+max(0,head)/saved if saved > 0 else None
        rows.append(dict(
            case=name, batch=j["batch"], mode=j["mode"] or "eager", accumulation=j["accumulation"], valid=valid,
            images_s=round(speed,2), ratio_vs_D=round(speed/base["images_s"],4),
            ms_batch=round(j["ms"],3), data_wait_ms=round(j["data_wait_ms"],3),
            **{f"block{i}_images_s":round(v,2) for i,v in enumerate(j["blocks_images_s"],1)},
            setup_s=round(j["setup_s"],2), first_batch_s=round(j["first_batch_s"],2),
            first_batch_excluding_loader_s=round(j["first_compute_s"],2),
            warm_1024_s=round(j["warm_s"],2), extra_startup_s_vs_D=round(head,2),
            crossover_images_vs_D=round(recovery) if recovery else None,
            steady_peak_reserved_mib=round(j["reserved_mib"]),
            maximum_allocated_mib=round(max(j["cold_peak_mib"],j["peak_mib"])),
            median_gpu_util_pct=median(util) if util else None, gpu_samples=len(util),
            unique_graphs=graphs, graph_breaks=sum(counters.get("graph_break",{}).values()),
            cudagraph_inputs=counters.get("inductor",{}).get("cudagraph_recorded_non_static_inputs",0),
            updates_warm=int(j["updates"]-j["steady_updates"]), updates_steady=int(j["steady_updates"]),
            steady_nonfinite_grads=j["steady_grad_nonfinite"], finite_loss=j["loss_finite"]))
    for row in rows:
        print(row["case"],row["mode"],row["images_s"],"images/s",row["ratio_vs_D"],"x baseline",
              "OK" if row["valid"] else "CHECK OVERFLOW/LOSS")
    if require_all:
        with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"wsl_compile")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    summarize(args.out,not args.partial)
