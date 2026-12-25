"""Regenerate EXP-004 MOTSynth metadata and evaluation data from the original videos.

Called by prepare_motsynth_cache when the EXP-002 records were not retained.
Training PNGs are encoded only in memory to match the original integrity records.
"""
import json

from input_data import images_at_t
from prepare_motsynth_full import (
    VERSION, FORMATS, annotations, convert, finish, source_paths, stamps, video_item,
)
from runs import atomic, check, digest, read, save_json
from common.bayer import rggb


def make_record(root, source, video, clips, targets, png_digest):
    movie, ann = source_paths(source, video)
    before = stamps((movie, ann))
    hashes = {f: [] for f in FORMATS}
    photos = []
    for n, clip in zip(targets, clips, strict=True):
        for fmt, pixels in images_at_t(clip[-1], [rggb(im) for im in clip], FORMATS):
            hashes[fmt].append(png_digest(pixels))
        photos.append(dict(id=int(video)*1000000+n, width=672, height=384, video=video,
                           frame_n=n, t=n-1, file_name=f"train/{video}/{n:06d}.png"))
    ann_hash, objects = annotations(ann, root, video)
    meta = dict(video=video, split="train", samples=len(photos), version=VERSION, source=before,
                png=hashes.pop("rgb"), video_sha256=digest(movie), label_sha256=ann_hash,
                boxes=sum(not o["iscrowd"] for o in objects), crowd=sum(o["iscrowd"] for o in objects))
    check(before == stamps((movie, ann)), f"Changed source {video}")
    with atomic(root / ".records" / (video + ".json")) as out:
        json.dump(dict(meta=meta, images=photos, annotations=objects), out, separators=(",", ":"), allow_nan=False)
    save_json(root / ".input_records" / (video + ".json"),
              dict(rgb=video_item(root, video, "train"), hashes=hashes))
    return meta


def complete_metadata(source, root, groups, pool):
    # Keep evaluation images in their original four formats for the common evaluator.
    jobs = {v: pool.submit(convert, source, root, v, part, False)
            for v, part in groups.items() if part != "train"}
    metas = {v: read(root / ".records" / (v + ".json"))["meta"]
             for v, part in groups.items() if part == "train"}
    for v, job in jobs.items():
        metas[v] = job.result()
    finish(root, groups, metas, False)
