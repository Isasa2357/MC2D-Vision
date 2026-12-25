"""Paired EXP-004 gains. Require the requested seeds in full before reporting means."""
import argparse
import csv
from statistics import mean, stdev

from plan import HOME, UA, MOT, FORMATS, METHODS, read, check
from repeat import ALL_SEEDS, condition
from report import compare, summarize
from runs import atomic


def seed_scores(dataset, seed):
    signatures = set()
    orders = {}
    rows = []
    for method in METHODS:
        current = {}
        for fmt in FORMATS:
            run = condition(dataset, seed, method, fmt)
            record = summarize(run)
            info = read(run.info)
            check(info["input_verified"] and info["initial_verified"], run.name)
            signatures.add((record["init"], info["attempts"][-1]["gpu"], info["code"]["cache"]))
            check(len(signatures) == 1, f"Different initial weights, GPU or cache in seed {seed}")
            for epoch, sha in enumerate(record["order"], 1):
                check(sha and orders.setdefault(epoch, sha) == sha, f"Sample order mismatch: {run.name}")
            current[fmt] = record
        if method == "none":
            baseline = current
        rows.append(dict(seed=seed, gpu=info["attempts"][-1]["gpu"], **compare(method, baseline, current)))
    return rows


def aggregate(groups):
    for method in METHODS:
        paired = [row for group in groups for row in group if row["method"] == method]
        check(len(paired) == len(groups), "Incomplete condition")
        for key in paired[0]:
            if not key.startswith(("best_", "avg6_15_")):
                continue
            vals = [row[key] for row in paired]
            yield dict(method=method, metric=key, n=len(vals),
                       **{f"seed{r['seed']}": r[key] for r in paired},
                       mean=mean(vals), sd=stdev(vals) if len(vals)>1 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(UA, MOT), required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=ALL_SEEDS, default=ALL_SEEDS)
    args = p.parse_args()
    check(len(set(args.seeds)) == len(args.seeds), "Duplicate seeds")
    seeds = sorted(args.seeds)
    groups = [seed_scores(args.dataset, seed) for seed in seeds]
    dest = HOME / "results" / "reports" / args.dataset / ("seeds_" + "".join(map(str, seeds)))
    for filename, rows in [("paired.csv", [r for g in groups for r in g]),
                           ("summary.csv", list(aggregate(groups)))]:
        with atomic(dest / filename) as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(dest / filename)


if __name__ == "__main__":
    main()
