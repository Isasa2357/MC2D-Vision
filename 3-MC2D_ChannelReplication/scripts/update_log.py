"""EXP-006 per-update diagnostics for a single production run.

Only retain small detached tensors until validation. No additional forward,
backward or clipping operations, and no per-step device-to-host transfer.
"""
import csv
import numpy as np
import torch

from runs import atomic, check


class UpdateLog:
    def __init__(self):
        self.batches = []
        self.before = []
        self.after = []
        self.grads = []
        self.rates = []
        self.losses = []

    def inputs(self, ids, labels):
        self.batches.append((" ".join(map(str, ids)), len(ids), sum(map(len, labels))))

    @torch.no_grad()
    def start(self, stem, groups):
        cfg = {g["param_group"]: g for g in groups}
        self.before.append(stem.detach().clone())
        self.grads.append(stem.grad.detach().clone())
        self.rates.append((cfg["stem"]["lr"], cfg["stem"]["weight_decay"],
                           cfg["weight"]["lr"], cfg["bias"]["lr"]))

    @torch.no_grad()
    def finish(self, stem, loss, batch):
        self.after.append(stem.detach().clone())
        self.losses.append(loss.detach().reshape(()) / batch)

    def save(self, run, epoch, norms, updates):
        n = len(norms)
        check(n and n == len(self.batches) == len(self.after) == len(self.grads),
              "Expected one optimizer update per training batch")
        before, after, grads, total, loss = [
            torch.stack(xs).float().cpu().numpy().astype(np.float64)
            for xs in (self.before, self.after, self.grads, norms, self.losses)]
        rates = np.asarray(self.rates)
        # Sum over the input channels. Use the actual measured FP32 states.
        k = before.sum(axis=2).reshape(n, -1)
        k_next = after.sum(axis=2).reshape(n, -1)
        delta = k_next - k
        adaptive = delta + (rates[:, 0]*rates[:, 1])[:, None]*k
        grad = grads[:, :, 0].reshape(n, -1)
        norm = lambda x: np.linalg.norm(x.reshape(n, -1), axis=1)
        total = total.reshape(n)
        limit = run.settings["clip"]
        factor = np.minimum(1., limit/(total+1e-6))
        remainder = np.maximum(0., total**2 - norm(grads)**2)
        one_norm = np.sqrt(remainder + norm(grad)**2)
        single = np.minimum(1., limit/(one_norm+1e-6))
        data = dict(loss=loss, stem_lr=rates[:, 0], stem_wd=rates[:, 1],
                    weight_lr=rates[:, 2], bias_lr=rates[:, 3],
                    total_grad=total, stem_grad=norm(grads), first_plane_grad=norm(grad),
                    grad_spread=np.abs(grads-grads[:, :, :1]).reshape(n, -1).max(axis=1),
                    clip_coef=factor, single_clip_coef_est=single,
                    K_before=norm(k), K_after=norm(k_next), K_step=norm(delta),
                    K_relative_step=norm(delta)/(norm(k)+1e-12), K_adaptive_step=norm(adaptive))
        check(all(np.isfinite(v).all() for v in data.values()), "Non-finite update diagnostics")
        with atomic(run.results/"updates"/f"epoch_{epoch:03d}.csv") as out:
            w = csv.writer(out)
            w.writerow(["epoch","step","update","image_ids","images","gt_boxes",*data])
            for i, batch in enumerate(self.batches):
                w.writerow([epoch, i+1, updates-n+i+1, *batch, *(v[i] for v in data.values())])
        return {"clip_coef_mean": float(factor.mean()), "clip_coef_min": float(factor.min()),
                "clip_single_gap_mean": float((single-factor).mean()),
                "stem_replica_grad_max": float(data["grad_spread"].max()),
                "K_step_mean": float(data["K_step"].mean()),
                "K_relative_step_mean": float(data["K_relative_step"].mean()),
                "K_adaptive_step_mean": float(data["K_adaptive_step"].mean()),
                "K_epoch_delta": float(np.linalg.norm(k_next[-1]-k[0]))}
