"""Audit source trials before pairing scores. Missing pairs never enter the mean."""
import argparse
import csv
from statistics import mean, stdev

from plan import environment, HOME, Trial, check, options, read, trials, verify
from evaluate_trial import source, output
from runs import atomic, save_json


def paired_summary(diffs):
    """Retain the size of opposing seed effects even if the signed mean cancels."""
    values = list(diffs.values())
    return dict(pairs=len(values), **diffs,
                mean_pt=mean(values) if values else None,
                sd_pt=stdev(values) if len(values)>1 else None,
                mean_abs_pt=mean(map(abs, values)) if values else None,
                max_abs_pt=max(map(abs, values), default=None))


def paired_curve(fmt, seed, x, y, left, right):
    """Compare only matched training epochs. Old A lacks per-step stem records."""
    for epoch in sorted(left.keys() & right.keys()):
        a, b = left[epoch], right[epoch]
        if a["updates"] != b["updates"]:
            continue
        row = dict(format=fmt, seed=seed, contrast=x+"-"+y, epoch=epoch, updates=a["updates"])
        for key in ("map", "train_probe_map", "train/loss", "val/loss", "grad_mean", "clip_fraction",
                    "K_relative_step_mean", "clip_coef_mean", "K_epoch_delta"):
            scale = 100 if key in ("map", "train_probe_map") else 1
            name = key+("_pt" if scale == 100 else "")
            row[name] = (float(a[key])-float(b[key]))*scale if a.get(key) and b.get(key) else None
        yield row


def collect(trial, run, args):
    info, _, _ = verify(run, args.data_root)
    with (run.results/"results.csv").open() as f:
        history = list(csv.DictReader(f))
    best = max(history, key=lambda row: float(row["map"]))
    check(len(history) == info["epoch"] and int(best["epoch"]) == info["best_epoch"]
          and float(best["map"]) == info["best_map"], "Metric history inconsistent")
    if isinstance(run, Trial):
        check(all(row["order_verified"] == "True" for row in history), "Sampler verification missing")
    if args.split == "val":
        scores = {k: float(v) for k, v in best.items() if v and
                  (k.startswith("ap") or k in ("map", "precision", "recall", "train_probe_map"))}
    else:
        result = read(output(trial, run, args.split)/"metrics.json")
        check(result["split"] == "test" and result["run"] == run.name and
              result["weights_sha256"] == info["best_sha256"] and result["manifest"] == info["manifest"]
              and result["epoch"] == info["best_epoch"], "Stale evaluation")
        scores = result["metrics"]
    attempt = info["attempts"][-1]
    audit = dict(path=str(run.results), best=info["best_sha256"],
                 source_initial=info.get("source_initial_sha256", info["initial_sha256"]),
                 initial=info["initial_sha256"], manifest=info["manifest"],
                 attempts=info["attempts"], code=info["code"])
    env = environment(attempt)
    check(all(environment(a) == env for a in info["attempts"] if a.get("gpu")),
          "Inconsistent training environments across attempts")
    if args.split == "val" and not args.references_only:
        audit["curve"] = {int(row["epoch"]): row for row in history}
    return dict(**scores, best_epoch=info["best_epoch"], epochs=info["epoch"],
                avg_images_s=mean(float(row["images_s"]) for row in history),
                peak_mib=max(float(row["peak_mib"]) for row in history)), audit, env


def write(path, rows):
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    selected = [t for t in trials().values() if t.dataset == args.dataset and t.seed in args.seeds]
    rows, audits, differences, curves = [], {}, [], []
    for fmt in sorted({t.format for t in selected}):
        scores, history = {}, {}
        for seed in args.seeds:
            group = {t.condition: t for t in selected if (t.format, t.seed) == (fmt, seed)}
            base = group["A"]
            sources = {k: source(t) for k, t in group.items()}
            sources["RGB"] = base.reference("rgb")
            common = None
            for c, run in sources.items():
                if args.references_only and c not in ("A", "RGB"):
                    continue
                row = dict(dataset=base.dataset, format=fmt, seed=seed, condition=c, run=run.name)
                rows.append(row)
                try:
                    metrics, audit, env = collect(base, run, args)
                    curve = audit.pop("curve", {})
                    audits[run.name] = audit
                    signature = audit["source_initial"], env
                    if common is None:
                        common = signature
                    check(signature == common, "GPU, software, fill, precision or source initial state differs")
                    row.update(status="ok", resumed=len(audit["attempts"])>1, **metrics)
                    scores[seed, c] = metrics["map"]
                    history[seed, c] = curve
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    row.update(status="unavailable", reason=str(exc))
                print(fmt, seed, c, row["status"], row.get("reason", ""))
                if args.references_only and row["status"] == "ok":
                    print(" ", env["gpu"], "default fill" if env["fill_uninitialized_memory"] else "--no-fill")
        if args.references_only:
            continue
        for x, y in [("B","A"), ("B","RGB"), ("A","RGB"), ("C","A"), ("D","B"), ("C","B"), ("D","A")]:
            if x not in sources or y not in sources:
                continue
            diffs = {f"seed{s}_pt": 100*(scores[s,x]-scores[s,y]) for s in args.seeds
                     if (s,x) in scores and (s,y) in scores}
            differences.append(dict(dataset=base.dataset, format=fmt, contrast=x+"-"+y,
                                    **paired_summary(diffs)))
            if "RGB" not in (x, y):
                for seed in args.seeds:
                    curves.extend(paired_curve(fmt, seed, x, y, history.get((seed,x), {}),
                                               history.get((seed,y), {})))
    out = HOME / "results/reports" / args.dataset / args.split / ("seeds_"+"".join(map(str,args.seeds)))
    if args.references_only:
        out = out / "references"
    write(out/"scores.csv", rows)
    if differences:
        write(out/"paired.csv", differences)
    if args.split == "val" and not args.references_only:
        write(out/"learning_curves.csv", curves)
    save_json(out/"audit.json", audits)
    print(out)
    return all(r["status"] == "ok" for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, queue=True)
    parser.add_argument("--split", choices=("val","test"), default="val")
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    check(len(set(args.seeds)) == len(args.seeds), "Duplicate seed")
    raise SystemExit(0 if report(args) else 1)
