"""Rerun a short section from the archived 74th-epoch checkpoint in a temporary project."""
from pathlib import Path
import argparse
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmark_graph as bg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["eager","graph"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=192)
    opts=parser.parse_args()
    if not 1 <= opts.steps < 701:
        parser.error("Resume probe must finish before the end of the epoch.")
    opts.seed,opts.format,opts.epochs=0,"rgb",100
    path=opts.out.resolve()
    if any(path.with_suffix(s).exists() for s in (".csv",".json")):
        parser.error("Please choose a fresh output name.")
    path.parent.mkdir(exist_ok=True,parents=True)
    ckpt=bg.ROOT/"weights/preliminary/main_rgb_seed0_wsl_b64/last.pt"
    assert ckpt.is_file()
    before=bg.digest(ckpt)
    original=bg.train.train
    def resume(args,name,weights,model,run,data):
        args.resume=True
        return original(args,name,weights,ckpt,run,data)
    with TemporaryDirectory(prefix="mc2d-graph-") as tmp, patch.object(bg.train,"train",resume):
        bg.benchmark(opts,Path(tmp),path)
    assert bg.digest(ckpt)==before
    import json
    import csv
    with path.with_suffix(".csv").open() as f:
        assert all(row['epoch']=='75' for row in csv.DictReader(f))
    result=json.loads(path.with_suffix(".json").read_text())
    result.update(source=before,resume_epoch=74,resume_script=bg.digest(Path(__file__)))
    bg.save_json(path.with_suffix(".json"),result)


if __name__ == "__main__":
    main()
