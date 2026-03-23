from typing import Dict

import torch
import torch.nn.functional as F

from .config import VATrainConfig


def focal_binary_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float, gamma: float):
    if logits.numel() == 0:
        return torch.tensor(0.0, device=targets.device)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, p, 1 - p)
    return (alpha * (1 - pt).pow(gamma) * bce).mean()


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0):
    p = prob.reshape(-1)
    t = target.reshape(-1)
    inter = (p * t).sum()
    return 1.0 - (2 * inter + eps) / (p.sum() + t.sum() + eps)


def contrastive_loss(sim: torch.Tensor, target: torch.Tensor, margin: float = 0.5):
    pos = sim[target > 0.5]
    neg = sim[target <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.tensor(0.0, device=sim.device)
    return F.relu(margin - pos.unsqueeze(1) + neg.unsqueeze(0)).mean()


def batch_loss(model_out: Dict, batch: Dict, cfg: VATrainConfig):
    device = batch["input_ids"].device
    mse_total = torch.tensor(0.0, device=device)
    focal_total = torch.tensor(0.0, device=device)
    dice_total = torch.tensor(0.0, device=device)
    ctr_total = torch.tensor(0.0, device=device)

    n = len(model_out["samples"])

    for i, s_out in enumerate(model_out["samples"]):
        spans = s_out["spans"]
        sim = s_out["sim"]
        pair_idx = s_out["pair_indices"]
        sel_logits = s_out["selection_logits"]
        va_fused = s_out["va_fused"]

        full_spans = batch["spans"][i].to(device)
        full_valid = batch["pair_valid"][i].to(device)
        full_va = batch["pair_va"][i].to(device)

        full_map = {(int(a), int(b)): j for j, (a, b) in enumerate(full_spans.tolist())}
        k = spans.size(0)
        aligned_valid = torch.zeros((k, k), dtype=torch.float, device=device)
        aligned_va = torch.zeros((k, k, 2), dtype=torch.float, device=device)

        for x, (s1, e1) in enumerate(spans.tolist()):
            i1 = full_map.get((int(s1), int(e1)))
            if i1 is None:
                continue
            for y, (s2, e2) in enumerate(spans.tolist()):
                i2 = full_map.get((int(s2), int(e2)))
                if i2 is None:
                    continue
                aligned_valid[x, y] = full_valid[i1, i2]
                aligned_va[x, y] = full_va[i1, i2]

        if pair_idx.numel() > 0:
            cand_t = aligned_valid[pair_idx[:, 0], pair_idx[:, 1]]
            cand_va = aligned_va[pair_idx[:, 0], pair_idx[:, 1]]
            focal_total = focal_total + focal_binary_loss(sel_logits, cand_t, cfg.focal_alpha, cfg.focal_gamma)

            pos_mask = cand_t > 0.5
            if pos_mask.any():
                mse_total = mse_total + F.mse_loss(va_fused[pos_mask], cand_va[pos_mask])

        if sim.numel() > 0:
            dice_total = dice_total + dice_loss(torch.sigmoid(sim), aligned_valid)
            ctr_total = ctr_total + contrastive_loss(sim, aligned_valid, margin=cfg.contrastive_margin)

    n = max(n, 1)
    loss = (
        cfg.mse_weight * (mse_total / n)
        + cfg.focal_weight * (focal_total / n)
        + cfg.dice_weight * (dice_total / n)
        + cfg.contrastive_weight * (ctr_total / n)
    )
    return loss, {
        "mse": float((mse_total / n).item()),
        "focal": float((focal_total / n).item()),
        "dice": float((dice_total / n).item()),
        "contrastive": float((ctr_total / n).item()),
        "total": float(loss.item()),
    }
