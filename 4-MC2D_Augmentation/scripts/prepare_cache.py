"""Build contiguous training-only RGB files with no frame duplication."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from types import SimpleNamespace
import cv2

from plan import CACHE, FRAME, DATA, reference, video_specs, check, read, digest
from runs import lock, atomic, save_json
from prepare_ua_detrac_full import SOURCE, resize, ua

ZIP = SOURCE / "DETRAC-Images.zip"


def convert(job):
    video, count, recipe, verify = job
    cv2.setNumThreads(1)
    path = CACHE / (video + ".rgb")
    marker = path.with_suffix(".json")
    if marker.exists():
        record = read(marker)
        check(
            record["recipe"] == recipe
            and record["count"] == count
            and path.stat().st_size == count * FRAME
            and digest(path) == record["sha256"],
            str(path),
        )
        return video, record["sha256"]
    check(not verify, f"Missing {marker}")
    h = sha256()
    seq = SimpleNamespace(movie=ZIP, name=video)
    with atomic(path, binary=True) as f:
        for n in range(1, count + 1):
            rgb = cv2.cvtColor(resize(ua.read_frame(seq, n)), cv2.COLOR_BGR2RGB)
            f.write(rgb)
            h.update(rgb)
    check(path.stat().st_size == count * FRAME, str(path))
    save_json(marker, dict(recipe=recipe, count=count, sha256=h.hexdigest()))
    return video, h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with lock(CACHE / ".build.lock"):
        recipe = reference("rgb").folder(DATA) / "recipe.json"
        counts = video_specs()
        if not args.verify:
            check(digest(ZIP) == read(recipe)["sources"][ZIP.name], "Wrong source ZIP")
        sha = digest(recipe)
        jobs = [(v, n, sha, args.verify) for v, n in counts.items()]
        hashes = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for v, h in pool.map(convert, jobs):
                hashes[v] = h
                print(f"{len(hashes)}/{len(counts)} {v}", flush=True)
        info = dict(recipe=sha, frames=counts, sha256=hashes)
        if args.verify:
            check(read(CACHE / "manifest.json") == info, "Cache changed")
        else:
            save_json(CACHE / "manifest.json", info)
        print(sum(counts.values()), "RGB frames", CACHE)


if __name__ == "__main__":
    main()
