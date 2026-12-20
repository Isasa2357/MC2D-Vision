"""Repeat a single full-batch run and pinpoint the first differing parameter update."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import benchmark_graph as bg
import torch


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("eager","graph"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--scratch",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=224)
    o=ap.parse_args()
    o.format,o.seed,o.epochs="rgb",0,3
    path=o.out.resolve()
    if path.with_suffix(".json").exists() or path.with_suffix(".csv").exists():
        ap.error("Choose an unused output name")
    scratch=o.scratch/o.mode
    scratch.mkdir(parents=True,exist_ok=False)
    step=0
    update=bg.tl.LoggedPoseTrainer.optimizer_step
    def inspect(trainer):
        nonlocal step
        step+=1
        if step > 32:
            return update(trainer)
        grads={k:p.grad.detach().cpu() for k,p in trainer.model.named_parameters() if p.grad is not None}
        update(trainer)
        state={k:t.detach().cpu() for k,t in trainer.model.state_dict().items()}
        torch.save(dict(scaled_grad=grads,after=state),scratch/f'{step}.pt')
    with TemporaryDirectory(prefix="mc2d-graph-") as tmp, patch.object(bg.tl.LoggedPoseTrainer,"optimizer_step",inspect):
        bg.benchmark(o,Path(tmp),path)
    other=scratch.parent/("eager" if o.mode=="graph" else "graph")
    if (other/"32.pt").is_file():
        result={}
        torch.set_num_threads(2)
        for i in range(1,33):
            a,b=[torch.load(scratch.parent/k/f'{i}.pt',map_location='cpu',weights_only=True)
                 for k in ("eager","graph")]
            for group in a:
                assert a[group].keys()==b[group].keys()
                if group in result:
                    continue
                report={}
                for name,x in a[group].items():
                    y=b[group][name]
                    assert x.dtype==y.dtype and x.shape==y.shape
                    xx=x.contiguous().reshape(-1).view(torch.uint8)
                    yy=y.contiguous().reshape(-1).view(torch.uint8)
                    if not torch.equal(xx,yy):
                        delta=(x.double()-y.double()).abs()
                        report[name]=dict(elements=x.numel(),different=int((x!=y).sum()),
                                          nonfinite=int((~torch.isfinite(delta)).sum()),
                                          max_abs=float(delta.nan_to_num().max()))
                if report:
                    result[group]=dict(step=i,tensors=report)
        bg.save_json(path.parent/"onset.json",result)
        print("First differences:",{g:[d["step"],len(d["tensors"])] for g,d in result.items()})


if __name__=="__main__":
    main()
