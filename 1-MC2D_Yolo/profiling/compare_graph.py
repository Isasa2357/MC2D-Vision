"""Compare matching benchmark_graph.py probes. No GPU or checkpoint loading."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(file):
    meta = json.loads(file.with_suffix(".json").read_text())
    with file.with_suffix(".csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert meta.get("complete") and meta["steps"] == len(rows)
    assert all(int(r["step"]) == i for i, r in enumerate(rows, 1))
    return meta, rows


def speed(meta, rows):
    # Fixed 32-step blocks, excluding first 32 steps of each epoch, all
    # fingerprinted blocks, and incomplete blocks. Includes data and optimization.
    snapshots = {int(i) for i in meta["snapshots"]}
    blocks = []
    for r in rows:
        i = int(r["step"])
        if not r["block_s"] or (i-1) % meta["nb"] < 32 or any(j in snapshots for j in range(i-31, i+1)):
            continue
        blocks.append(float(r["block_s"]))
    train = [e["train_s"] for e in meta["epochs"]]
    val = [e["val_s"] for e in meta["epochs"]]
    count = sum(int(r["batch"]) for r in rows)
    return dict(blocks=len(blocks), steady_images_s=2048*len(blocks)/sum(blocks) if blocks else None,
                train_s=train, val_s=val, capture_s=meta["capture_s"],
                train_images_s=count/sum(train) if len(rows)==len(train)*701 else None,
                train_val_s=sum(train)+sum(val) if train else None,
                max_allocated_mib=max((e['peak_mib'] for e in meta['epochs']),default=None),
                max_reserved_mib=max((e['reserved_mib'] for e in meta['epochs']),default=None))


def compare(a,b):
    m,x = read(a)
    n,y = read(b)
    for k in ("format","seed","initial","source","order","device","torch","steps","nb","script"):
        if m[k]!=n[k]:
            raise ValueError(f"Cannot compare: {k} changed")
    assert m["snapshots"].keys()==n["snapshots"].keys()
    diffs={}
    for i,v in m["snapshots"].items():
        for k,h in v.items():
            if n["snapshots"][i][k]!=h:
                diffs.setdefault(k,[]).append(int(i))
    different={}
    for k in ("loss_bits","scale","lr","batch","epoch"):
        indices=[i for i,(r,s) in enumerate(zip(x,y),1) if r[k]!=s[k]]
        if indices:
            different[k]=dict(count=len(indices),first=indices[0])
    data=dict(left=a.name,right=b.name,format=m["format"],steps=len(x),images=sum(int(r["batch"]) for r in x),
              replays=[m["replay"],n["replay"]],checked_steps=list(map(int,m["snapshots"])),
              snapshot_differences=diffs,step_differences=different,
              max_abs_loss_diff=max(abs(float(r["loss"])-float(s["loss"])) for r,s in zip(x,y)),
              same_validation=([e["val"] for e in m["epochs"]]==[e["val"] for e in n["epochs"]]
                               if m["epochs"] or n["epochs"] else None),
              updates=[[e["updates"] for e in md["epochs"]] for md in (m,n)],
              timings={a.name:speed(m,x),b.name:speed(n,y)})
    data["all_checked_equal"]=(not diffs and not different and data["same_validation"] is not False
                                and data["updates"][0]==data["updates"][1])
    for tag,path in [(a.name,a),(b.name,b)]:
        gpu=path.parent/(tag+"_gpu.csv")
        if gpu.exists():
            with gpu.open() as f:
                values=[float(r["gpu_percent"]) for r in csv.DictReader(f) if r["phase"]=="train" and r["gpu_percent"]]
            if values:
                data["timings"][tag]["gpu_median_pct"]=median(values)
    return data


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path)
    p.add_argument("right",type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.left,args.right),indent=2))
