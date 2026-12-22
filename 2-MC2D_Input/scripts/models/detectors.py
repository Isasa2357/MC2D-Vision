"""Both models start from scratch. Inputs are fixed-size RGB-order [0,1]."""

import torch
from torch import nn
from torchvision.ops import box_convert


def build(run, names):
    if run.model == "yolo26n":
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel

        net = DetectionModel("yolo26n.yaml", nc=len(names), verbose=False)
        net.args = get_cfg(overrides={"epochs": run.settings["epochs"]})
        net.names = dict(enumerate(names))
        net.end2end = True
        net.model[-1].max_det = run.settings["max_det"]
        return net

    from transformers import YolosConfig, YolosForObjectDetection

    cfg = YolosConfig(image_size=[run.size, run.size], patch_size=16, hidden_size=192,
                      num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                      num_detection_tokens=100, use_mid_position_embeddings=False,
                      id2label=dict(enumerate(names)), label2id={v: k for k, v in enumerate(names)})
    net = YolosForObjectDetection(cfg)
    # Transformers 4.57 leaves raw token parameters at zero. Break query symmetry.
    emb = net.vit.embeddings
    for param in (emb.cls_token, emb.detection_tokens, emb.position_embeddings):
        nn.init.trunc_normal_(param, std=cfg.initializer_range)
    return net


def criterion(model, run, epoch):
    if run.model == "yolo26n":
        if getattr(model, "criterion", None) is None:
            model.criterion = model.init_criterion()
        # The Ultralytics trainer calls E2ELoss.update after each epoch.
        while model.criterion.updates < epoch - 1:
            model.criterion.update()


def targets_for(run, images, labels):
    """labels: per-image (class, cx, cy, w, h) in normalized coordinates."""
    if run.model == "yolo26n":
        rows = torch.cat(labels).to(images.device, non_blocking=True)
        ids = torch.cat([torch.full((len(t),), i) for i, t in enumerate(labels)])
        return dict(img=images, batch_idx=ids.to(images.device, non_blocking=True),
                     cls=rows[:, :1], bboxes=rows[:, 1:])
    return [{"class_labels": t[:, 0].long().to(images.device, non_blocking=True),
                "boxes": t[:, 1:].to(images.device, non_blocking=True)} for t in labels]


def loss_for(model, run, images, labels):
    targets = targets_for(run, images, labels)
    if run.model == "yolo26n":
        loss, parts = model(targets)
        return loss.sum(), {k: v.detach() for k, v in parts.items()}
    out = model(pixel_values=images, labels=targets)
    return out.loss, {k: v.detach() for k, v in out.loss_dict.items()}


def predict(model, run, images, labels=None, losses=None):
    """Return B x 100 x 6 (xyxy pixels, score, zero-based foreground ID)."""
    targets = targets_for(run, images, labels) if losses is not None else None
    if run.model == "yolo26n":
        outputs = model(images)
        if losses is not None:
            total, parts = model.loss(targets, outputs)
            losses.update(parts)
            losses["loss"] = total.sum() / len(images)
        pred = outputs[0]
        if pred.shape[-1] != 6:
            raise RuntimeError(f"Expected end-to-end YOLO output, got {pred.shape}")
        return pred.float()
    result = model(pixel_values=images, labels=targets)
    if losses is not None:
        losses.update(result.loss_dict)
        losses["loss"] = result.loss
    scores, classes = result.logits.float().softmax(-1)[..., :-1].max(-1)
    boxes = box_convert(result.pred_boxes.float(), "cxcywh", "xyxy") * run.size
    return torch.cat((boxes, scores.unsqueeze(-1), classes.unsqueeze(-1)), dim=-1)


def adamw(model, cfg):
    params = {"decay": [], "norm": [], "bias": []}
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            key = "bias" if "bias" in name else (
                "norm" if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)) else "decay")
            params[key].append(p)
    groups = [dict(params=v, role=k, weight_decay=cfg["decay"] if k == "decay" else 0.)
              for k, v in params.items()]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=1e-8,
                             fused=next(model.parameters()).is_cuda)
