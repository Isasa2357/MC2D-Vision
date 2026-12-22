"""Record model inputs and optimization diagnostics without changing the sampler."""
from contextlib import contextmanager
import csv
import shutil
import subprocess

import cv2
import numpy as np
import torch

from runs import atomic, check, save_json


def input_layer(model, run):
    if run.is_yolo:
        return model.model[0].conv.weight
    return model.vit.embeddings.patch_embeddings.projection.weight


def samples(run, epoch, images, ids, targets, entries):
    """Capture the exact normalized NCHW tensor, before autocast."""
    root = run.results / "input_samples"
    if (root / "index.json").exists():
        return
    names = dict(entries)
    for i, tensor in enumerate(images[:3].detach().cpu()):
        arr = tensor.numpy()
        folder = root / f"sample_{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        check(np.isfinite(arr).all() and 0 <= arr.min() <= arr.max() <= 1, "Invalid input range")
        same = bool(np.array_equal(arr[0], arr[1]) and np.array_equal(arr[1], arr[2]))
        if run.format in ("gray1", "bayer1"):
            check(same, "Single-channel replicas differ")
        np.save(folder / "input.npy", arr)
        frame = np.rint(arr * 255).astype(np.uint8)
        bgr = np.ascontiguousarray(frame[::-1].transpose(1, 2, 0))
        check(cv2.imwrite(str(folder / "combined.png"), bgr), "Cannot write combined image")
        for j, plane in enumerate(frame, 1):
            check(cv2.imwrite(str(folder / f"ch{j}.png"), plane), "Cannot write channel image")
        for cls, x, y, w, h in targets[i].tolist():
            left, top, right, bottom = np.rint(np.array(
                [x-w/2, y-h/2, x+w/2, y+h/2]) * np.tile(arr.shape[1:][::-1], 2)).astype(int)
            cv2.rectangle(bgr, (left, top), (right, bottom), (0, 255, 0), 1)
            cv2.putText(bgr, str(int(cls)), (left, max(top, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        .35, (0, 255, 255), 1, cv2.LINE_AA)
        check(cv2.imwrite(str(folder / "annotation.png"), bgr), "Cannot write label image")
        flat = arr.reshape(3, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(flat)
        save_json(folder / "stats.json", dict(
            image_id=ids[i], file=names[ids[i]], epoch=epoch, same=same,
            class_cxcywh=targets[i].tolist(), mean=flat.mean(1).tolist(), std=flat.std(1).tolist(),
            min=flat.min(1).tolist(), max=flat.max(1).tolist(),
            correlation=[[float(v) if np.isfinite(v) else None for v in row] for row in corr]))
    save_json(root / "index.json", dict(epoch=epoch, ids=list(ids[:3]), format=run.format))


def channels(tensor):
    return tensor.detach().transpose(0, 1).reshape(3, -1)


def summarize(run, epoch, layer, initial, gradients, total_norms):
    """Pre-clip gradients per step and raw FP32 weights after the last step."""
    w = channels(layer).cpu()
    diff = w - channels(initial).cpu()
    unit = torch.nn.functional.normalize(w, dim=1)
    g = torch.stack(gradients).cpu()
    n = torch.stack(total_norms).cpu()
    values = {"clip_fraction": (n > run.settings["clip"]).float().mean().item(),
              "grad_max": n.max().item(), "grad_std": n.std(unbiased=False).item(),
              "grad_mean": n.mean().item()}
    for i in range(3):
        key = f"input/ch{i+1}_"
        values[key+"weight"] = w[i].norm().item()
        values[key+"delta"] = diff[i].norm().item()
        values[key+"grad"] = g[:, i].mean().item()
        values[key+"grad_max"] = g[:, i].max().item()
        for j in range(i+1, 3):
            values[f"input/cos{i+1}{j+1}"] = torch.dot(unit[i], unit[j]).item()
    check(all(np.isfinite(v) for v in values.values()), "Invalid input layer statistics")
    with atomic(run.weights / "input_layer" / f"epoch_{epoch:03d}.npy", binary=True) as out:
        np.save(out, layer.detach().cpu().numpy())
    return values


@contextmanager
def gpu_log(run, device):
    """Best-effort device-wide sampling. Never block the training loop on NVML."""
    exe = shutil.which("nvidia-smi")
    if device.type != "cuda" or not exe:
        yield
        return
    fields = "timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw"
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    path = run.results / "gpu_usage.csv"
    with path.open("a") as out:
        if out.tell() == 0:
            csv.writer(out).writerow(fields.split(","))
            out.flush()
        try:
            proc = subprocess.Popen([exe, "-i", uuid, "--query-gpu="+fields,
                                     "--format=csv,noheader,nounits", "-l", "1"],
                                    stdout=out, stderr=subprocess.DEVNULL)
        except OSError as exc:
            print(f"GPU sampling unavailable: {exc}")
            yield
            return
        try:
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                print(f"GPU sampling exited with status {proc.returncode}")
