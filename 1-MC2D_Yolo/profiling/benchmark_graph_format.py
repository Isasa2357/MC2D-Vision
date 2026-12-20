"""Single-condition input-format check without rebuilding unrelated YOLO caches."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import benchmark_graph as bg
from experiment import DATA
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import img2label_paths, get_hash


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['graph','eager'])
    ap.add_argument('--format',required=True,choices=bg.CFG['representations'])
    ap.add_argument('--steps',type=int,default=64)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--out',type=Path,required=True)
    opts=ap.parse_args()
    opts.epochs=1
    if not 1<=opts.steps<701:
        ap.error('Short probes only')
    out=opts.out.resolve()
    if any(out.with_suffix(s).exists() for s in ('.json','.csv')):
        ap.error('Choose a fresh output name')
    out.parent.mkdir(parents=True,exist_ok=True)

    def shared_labels(ds, cache_path, current_hash):
        # All representations share annotation bytes and frame dimensions.
        # Verify both the source cache and the per-file labels before using it.
        rgb=DATA/'rgb'
        target=DATA/opts.format
        src=rgb/cache_path.relative_to(target)
        obj=np.load(src,allow_pickle=True).item()
        files=[row['im_file'] for row in obj['labels']]
        labels=img2label_paths(files)
        scan=(ds.use_keypoints,len(ds.data['names']),ds.data.get('kpt_shape'),ds.single_cls)
        assert obj['hash']==get_hash(labels+files+[str(scan)])
        assert len(files)==len(ds.im_files)
        for row, im, ref, lab in zip(obj['labels'],ds.im_files,labels,ds.label_files):
            assert Path(row['im_file']).relative_to(rgb)==Path(im).relative_to(target)
            assert Path(lab).relative_to(target)==Path(ref).relative_to(rgb)
            assert Path(lab).read_bytes()==Path(ref).read_bytes()
            row['im_file']=im
        return obj, True

    with TemporaryDirectory(prefix="mc2d-graph-") as tmp, patch.object(
            YOLODataset, "_load_or_scan_cache", shared_labels):
        bg.benchmark(opts,Path(tmp),out)


if __name__=="__main__":
    main()
