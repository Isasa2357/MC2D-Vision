"""Compare completed trials on validation only. All AP and differences in percentage points."""

import argparse
import csv
from statistics import mean

from plan import MOT, add_dataset, HOME, FORMATS, METHODS, check, trial, reference, read
from runs import atomic, state


def summarize(run):
    check(state(run) == "skip", f"Not completed: {run.name}")
    info = read(run.info)
    rows = read(run.results / "history.json")
    check(len(rows) == info["epoch"] and max(x["map"] for x in rows) == info["best_map"], run.name)
    middle = [x["map"] for x in rows if 6 <= x["epoch"] <= 15]
    check(len(middle) == 10, "Missing epochs")
    return dict(
        best=100 * info["best_map"],
        epoch=info["best_epoch"],
        avg6_15=100 * mean(middle),
        init=info["initial_sha256"],
        order=[x.get("order_sha256") for x in rows],
    )


def compare(method, base, current):
    row = dict(method=method)
    for f in FORMATS:
        row[f + "_best_epoch"] = current[f]["epoch"]
    for metric in ("best", "avg6_15"):
        gains = {}
        for f in FORMATS:
            key = metric + "_" + f
            row[key] = current[f][metric]
            gains[f] = row[key] - base[f][metric]
            row[key + "_gain"] = gains[f]
        for f in FORMATS[1:]:
            row[metric + "_" + f + "_gain_minus_rgb"] = gains[f] - gains["rgb"]
        row[metric + "_bayer3_minus_bayer1"] = current["bayer3"][metric] - current["bayer1"][metric]
        row[metric + "_temporal_gain"] = gains["bayer3"] - gains["bayer1"]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--baseline", choices=("train", "reuse"), required=True)
    args = p.parse_args()
    reuse = args.baseline == "reuse"
    check(not reuse or args.workers == 6, "Cannot reuse with different workers")
    output = []
    orders = {}
    for m in METHODS:
        runs = {f: reference(f, args.dataset) if m == "none" and reuse else trial(f, m, args.workers, dataset=args.dataset) for f in FORMATS}
        pending = [f for f, r in runs.items() if not r.info.exists() or read(r.info)["status"] != "completed"]
        if pending:
            print("Pending", m, *pending)
            if m == "none":
                return
            continue
        scores = {f: summarize(r) for f, r in runs.items()}
        if m == "none":
            base = scores
        for record in scores.values():
            check(record["init"] == base["rgb"]["init"], "Initial weights differ")
            for i, sha in enumerate(record["order"]):
                if sha:
                    check(orders.setdefault(i, sha) == sha, "Sample order differs")
        output.append(compare(m, base, scores))
    prefix = "pilot_mot" if args.dataset == MOT else "pilot"
    path = HOME / "results" / f"{prefix}_{args.baseline}_w{args.workers}.csv"
    with atomic(path) as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    print(path, len(output), "rows including baseline")


if __name__ == "__main__":
    main()
