"""Attribute Kineto kernel and CUDA API events to the originating host-side range."""

from collections import Counter
import json
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
trace = json.loads((here / "trace.json").read_text(encoding="utf-8"))
events = [x for x in trace["traceEvents"] if x.get("ph") == "X"]
sections = [x for x in events if x["cat"] == "user_annotation" and x["name"].startswith("section_")]
calls = [x for x in events if x["cat"] in ("cuda_runtime", "cuda_driver")]
kernels = [x for x in events if x["cat"] == "kernel"]
steps = sum(x["name"] == "section_forward" for x in sections)
by_launch = {}
syncs = Counter()
for block in sections:
    name = block["name"].removeprefix("section_")
    for x in calls:
        # The CPU regions are sequential. Autograd dispatches work on another host thread.
        if block["pid"] == x["pid"] and block["ts"] <= x["ts"] < block["ts"] + block["dur"]:
            by_launch[x["args"]["correlation"]] = name
            if x["name"] == "cudaStreamSynchronize":
                syncs[name] += 1

ops = {x["args"].get("External id"): x["name"] for x in events if x["cat"] == "cpu_op"}
counts, elapsed, op_time = Counter(), Counter(), Counter()
for kernel in kernels:
    name = by_launch.get(kernel["args"]["correlation"], "unassigned")
    counts[name] += 1
    ms = kernel["dur"] / (steps * 1000)
    elapsed[name] += ms
    op_time[ops.get(kernel["args"].get("External id"), "other")] += ms

summary = {
    "steps": steps,
    "kernels_per_batch": len(kernels) / steps,
    "kernel_median_us": median(x["dur"] for x in kernels),
    "fraction_under_5us": sum(x["dur"] < 5 for x in kernels) / len(kernels),
    "sum_kernel_ms_per_batch": sum(elapsed.values()),
    "stream_sync_per_batch": sum(syncs.values()) / steps,
    "sections": {k: {"kernel_ms": elapsed[k], "kernels": counts[k] / steps,
                     "stream_sync": syncs[k] / steps} for k in counts.keys() | syncs.keys()},
    "top_gpu_ops_ms": dict(op_time.most_common(12)),
}
(here / "trace_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
