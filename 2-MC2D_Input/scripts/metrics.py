"""Common COCO bbox metrics in the letterboxed input coordinate system."""

from collections import defaultdict

from faster_coco_eval import COCO, COCOeval_faster
import numpy as np
import torch

from models.detectors import predict
from runs import check


@torch.inference_mode()
def detect(net, run, batches, device, *, losses=None, observer=None):
    net.eval()
    results = []
    sums = {}
    seen = 0
    for images, ids, labels in batches:
        x = images.to(device, non_blocking=True).float().div_(255)
        parts = {} if losses is not None else None
        output = predict(net, run, x, labels, parts)
        if observer is not None:
            observer(output, x, ids, labels)
        pred = output.cpu().numpy()
        if parts is not None:
            seen += len(images)
            for k, value in parts.items():
                sums[k] = sums.get(k, 0) + value.float() * len(images)
        check(np.isfinite(pred).all(), "Non-finite prediction")
        for image_id, rows in zip(ids, pred):
            rows = rows[rows[:, 4] >= run.settings["conf"]]
            rows[:, :4] = rows[:, :4].clip(0, (run.width, run.height, run.width, run.height))
            rows[:, 2:4] -= rows[:, :2]
            for x, y, w, h, score, label in rows.tolist():
                if w > 0 and h > 0:
                    results.append(dict(image_id=image_id, category_id=int(label) + 1,
                                        bbox=[x, y, w, h], score=score))
    if losses is not None:
        losses.update({"val/" + k: float(value) / seen for k, value in sums.items()})
        check(all(np.isfinite(v) for v in losses.values()), "Non-finite validation loss")
    return results


def mean_valid(a):
    valid = a[a >= 0]
    return float(valid.mean()) if valid.size else None


def metrics(gt, detections):
    # Construct a bbox-only COCO object; loadRes would also allocate polygon masks.
    dt = COCO(dict(images=gt.dataset["images"], categories=gt.dataset["categories"],
                   annotations=[dict(d, id=i, iscrowd=0, area=d["bbox"][2]*d["bbox"][3])
                                for i, d in enumerate(detections, 1)]))
    evaluator = COCOeval_faster(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    # IoU x recall x category x area x maxDets. Use all 100 predictions per image.
    p = np.asarray(evaluator.eval["precision"])[..., -1]
    result = {"map": mean_valid(p[:, :, :, 0]), "ap50": mean_valid(p[0, :, :, 0]),
              "ap75": mean_valid(p[5, :, :, 0])}
    check(result["map"] is not None, "No non-crowd ground truth to evaluate")
    for i, area in enumerate(evaluator.params.areaRngLbl[1:], 1):
        result["ap_" + area] = mean_valid(p[:, :, :, i])
    for i, category in enumerate(evaluator.params.catIds):
        result["ap_" + gt.cats[category]["name"]] = mean_valid(p[:, :, i, 0])
    return result


def precision_recall(gt, detections):
    """Micro P/R at score >= .25, IoU >= .50. Match positives before crowd."""
    groups = defaultdict(list)
    positives = 0
    for obj in gt.dataset["annotations"]:
        groups[obj["image_id"], obj["category_id"]].append(obj)
        positives += not obj["iscrowd"]
    predictions = defaultdict(list)
    for d in detections:
        if d["score"] >= 0.25:
            predictions[d["image_id"], d["category_id"]].append(d)
    tp = fp = 0
    for key, det in predictions.items():
        truth = groups[key]
        if not truth:
            fp += len(det)
            continue
        ranked = sorted(det, key=lambda d: -d["score"])
        boxes = np.array([o["bbox"] for o in truth])
        crowd = np.array([bool(o["iscrowd"]) for o in truth])
        ga = boxes[:, 2] * boxes[:, 3]
        used = np.zeros(len(truth), dtype=bool)
        for d in ranked:
            xywh = np.asarray(d["bbox"])
            da = xywh[2] * xywh[3]
            lo = np.maximum(xywh[:2], boxes[:, :2])
            hi = np.minimum(xywh[:2] + xywh[2:], boxes[:, :2] + boxes[:, 2:])
            inter = np.maximum(hi - lo, 0).prod(axis=1)
            overlap = inter / np.where(crowd, da, da + ga - inter)
            available = np.where(used | crowd, -1, overlap)
            best = available.argmax()
            if available[best] >= 0.5:
                tp += 1
                used[best] = True
            elif not (crowd & (overlap >= 0.5)).any():
                fp += 1
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(positives, 1),
            "tp": tp, "fp": fp, "fn": positives - tp}
