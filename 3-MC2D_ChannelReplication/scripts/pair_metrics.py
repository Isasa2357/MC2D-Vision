"""Read-only paired diagnostics. Zero-denominator metrics are blank in the CSV."""
from contextlib import contextmanager
import math
import torch

HEADS = ("one2one", "one2many")


@contextmanager
def capture_assignments(criterion):
    """Observe exactly the GT indices used by the native E2E loss, even for empty batches."""
    assignments = {}
    handles = []

    def hook(name):
        def capture(module, inputs, output):
            _, _, scores, mask, indices = output
            foreground = mask.detach().bool()
            assignments[name] = (foreground, indices.detach().long(), scores.detach().float().sum(-1))
        return capture

    try:
        for name in HEADS:
            handles.append(getattr(criterion, name).assigner.register_forward_hook(hook(name)))
        yield assignments
    finally:
        for handle in handles:
            handle.remove()
    if set(assignments) != set(HEADS):
        raise RuntimeError("Missing YOLO26 assigner output")


def assignment_metrics(left, right):
    """Rows align by image and anchor. Ground-truth indices are local to each image."""
    a, ia, sa = left
    b, ib, sb = right
    if a.shape != b.shape:
        raise ValueError("Unaligned assignment grids")
    both = a & b
    union = a | b
    same = both & (ia == ib)
    n_a, n_b, n_both, n_union, n_same, changed_images = torch.stack([
        a.sum(), b.sum(), both.sum(), union.sum(), same.sum(),
        (union & ~same).any(dim=1).sum()]).tolist()
    return dict(left_pos=n_a, right_pos=n_b, union=n_union, same_gt=n_same,
                left_only=n_a-n_both, right_only=n_b-n_both, reassigned=n_both-n_same,
                changed_images=changed_images,
                mask_iou=n_both/n_union if n_union else None,
                gt_agreement=n_same/n_union if n_union else None,
                score_l1=float((sa-sb).abs().sum()))


def numeric(x):
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def tensor_metrics(a, b, atol, rtol):
    a, b = numeric(a).reshape(-1), numeric(b).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("Unaligned tensors")
    diff = (a-b).abs()
    # Reduction in double limits cancellation when the two vectors nearly coincide.
    maximum, max_rel, delta, norm = torch.stack([
        diff.max(), (diff / b.abs().clamp_min(torch.finfo(b.dtype).eps)).max(),
        torch.linalg.vector_norm(diff, dtype=torch.float64),
        torch.linalg.vector_norm(b, dtype=torch.float64)]).tolist()
    if not all(map(math.isfinite, (maximum, max_rel, delta, norm))):
        raise FloatingPointError("Non-finite comparison metric")
    return dict(abs=maximum, rel=max_rel, close=torch.allclose(a, b, atol=atol, rtol=rtol),
                diff_l2=delta, rel_l2=delta/norm if norm else None)


def vector_metrics(a, b):
    a, b = numeric(a).flatten(), numeric(b).flatten()
    # No multiplication for sign comparisons: very small products can underflow.
    both = (a != 0) & (b != 0)
    opposite = both & (a.signbit() != b.signbit())
    count, nz, zero_mismatch = torch.stack([
        opposite.sum(), both.sum(), ((a == 0) ^ (b == 0)).sum()]).tolist()
    na, nb, dot = torch.stack([torch.linalg.vector_norm(a, dtype=torch.float64),
                              torch.linalg.vector_norm(b, dtype=torch.float64),
                              (a*b).sum(dtype=torch.float64)]).tolist()
    return dict(elements=a.numel(), opposite_signs=count, flip_rate=count/a.numel(),
                nonzero_pairs=nz, nonzero_flip_rate=count/nz if nz else None,
                zero_mismatch=zero_mismatch, left_l2=na, right_l2=nb,
                cosine=max(-1., min(1., dot/(na*nb))) if na and nb else None)


def parameter_at(layout, index):
    for name, n in layout:
        if index < n:
            return name, index
        index -= n
    raise IndexError("Parameter offset out of bounds")


def compare(left, right, args):
    row = {}
    for side, (stats, _, _, _) in zip(("left", "right"), (left, right)):
        row.update({f"{side}_{key}": val for key, val in stats.items()})
    if left[3] != right[3]:
        raise ValueError("Different parameter layouts for downstream gradients")
    for key, a in left[1].items():
        b = right[1][key]
        fields = tensor_metrics(a, b, args.atol, args.rtol)
        if key in ("grad", "tail_grad", "K_update", "tail_update"):
            fields.update(vector_metrics(a, b))
        row.update({f"{key}_{k}": v for k, v in fields.items()})
    for head in HEADS:
        stats = assignment_metrics(left[2][head], right[2][head])
        row.update({f"{head}_{k}": v for k, v in stats.items()})
    # Bias warmup starts at 0.1 when other groups still have LR=0.
    # Split by parameter name using the same bias convention as the optimizer.
    du, dv = left[1]["tail_update"], right[1]["tail_update"]
    sizes = [n for name, n in left[3]]
    for group, take_bias in (("bias", True), ("nonbias", False)):
        vectors = [torch.cat([v for v, (name, _) in zip(t.split(sizes), left[3])
                              if ("bias" in name) == take_bias]) for t in (du, dv)]
        stats = vector_metrics(*vectors)
        row.update({f"{group}_update_{k}": v for k, v in stats.items()})
    ga, gb = left[1]["tail_grad"], right[1]["tail_grad"]
    diff = (left[1]["tail_update"]-right[1]["tail_update"]).abs()
    i = int(diff.argmax())
    row["max_update_diff_index"] = i
    row["max_update_diff_layer"], row["max_update_diff_offset"] = parameter_at(left[3], i)
    row["left_grad_at_max_update_diff"] = float(ga[i])
    row["right_grad_at_max_update_diff"] = float(gb[i])
    row["tail_update_abs_gt_0p001"] = int((diff > 0.001).sum())
    return row
