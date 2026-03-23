from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TrainingConfig


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt).pow(self.gamma) * ce).mean()


def dice_loss(prob: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    prob = prob.contiguous().view(-1)
    target = target.contiguous().view(-1)
    inter = (prob * target).sum()
    denom = prob.sum() + target.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def contrastive_matching_loss(sim: torch.Tensor, binary_target: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    pos = sim[binary_target > 0.5]
    neg = sim[binary_target <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.tensor(0.0, device=sim.device)

    loss = F.relu(margin - pos.unsqueeze(1) + neg.unsqueeze(0))
    return loss.mean()


def _label_alignment(
    spans_pruned: torch.Tensor,
    spans_all: torch.Tensor,
    pair_labels_all: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[Tuple[int, int], int]]:
    span_map_all = {(int(s), int(e)): idx for idx, (s, e) in enumerate(spans_all.tolist())}
    k = spans_pruned.size(0)
    aligned = torch.zeros((k, k), dtype=torch.long, device=pair_labels_all.device)

    for i, (s1, e1) in enumerate(spans_pruned.tolist()):
        idx_i = span_map_all.get((int(s1), int(e1)), None)
        if idx_i is None:
            continue
        for j, (s2, e2) in enumerate(spans_pruned.tolist()):
            idx_j = span_map_all.get((int(s2), int(e2)), None)
            if idx_j is None:
                continue
            aligned[i, j] = pair_labels_all[idx_i, idx_j]

    return aligned, span_map_all


def compute_aste_loss(
    model_out: Dict,
    batch: Dict,
    cfg: TrainingConfig,
    ce_loss_fn: nn.Module,
    focal_loss_fn: nn.Module,
) -> Tuple[torch.Tensor, Dict[str, float], List[List[int]]]:
    device = batch["input_ids"].device
    total_ce = torch.tensor(0.0, device=device)
    total_focal = torch.tensor(0.0, device=device)
    total_dice = torch.tensor(0.0, device=device)
    total_contrastive = torch.tensor(0.0, device=device)
    n_samples = len(model_out["samples"])

    candidate_targets = []

    for i, sample_out in enumerate(model_out["samples"]):
        spans_pruned = sample_out["spans"]
        sim = sample_out["sim"]
        pair_logits = sample_out["pair_logits"]
        pair_indices = sample_out["pair_indices"]

        spans_all = batch["all_spans"][i].to(device)
        pair_labels_all = batch["pair_labels"][i].to(device)

        aligned_labels, _ = _label_alignment(spans_pruned, spans_all, pair_labels_all)
        binary_target = (aligned_labels > 0).float()

        if pair_indices.numel() > 0:
            targets = aligned_labels[pair_indices[:, 0], pair_indices[:, 1]]
            candidate_targets.append(targets.detach().cpu().tolist())
            total_ce = total_ce + ce_loss_fn(pair_logits, targets)
            total_focal = total_focal + focal_loss_fn(pair_logits, targets)
        else:
            candidate_targets.append([])

        if sim.numel() > 0:
            sim_prob = torch.sigmoid(sim)
            total_dice = total_dice + dice_loss(sim_prob, binary_target, smooth=cfg.dice_smooth)
            total_contrastive = total_contrastive + contrastive_matching_loss(
                sim, binary_target, margin=cfg.contrastive_margin
            )

    n = max(n_samples, 1)
    total = (
        cfg.ce_weight * (total_ce / n)
        + cfg.focal_weight * (total_focal / n)
        + cfg.dice_weight * (total_dice / n)
        + cfg.contrastive_weight * (total_contrastive / n)
    )

    logs = {
        "ce": float((total_ce / n).item()),
        "focal": float((total_focal / n).item()),
        "dice": float((total_dice / n).item()),
        "contrastive": float((total_contrastive / n).item()),
        "total": float(total.item()),
    }

    return total, logs, candidate_targets
