from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import TrainingConfig
from .losses import FocalLoss, compute_aste_loss
from .metrics import decode_triplets, error_analysis, exact_match_scores


@torch.no_grad()
def run_inference_epoch(model, dataloader, device, tau: float) -> Tuple[List[List[Tuple]], List[List[Tuple]], float]:
    model.eval()
    ce = torch.nn.CrossEntropyLoss()
    focal = FocalLoss()
    pred_all, gold_all = [], []
    losses = []

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

        out = model(batch, tau=tau)
        loss, _, _ = compute_aste_loss(out, batch, TrainingConfig(), ce, focal)
        losses.append(float(loss.item()))

        for i, sample_out in enumerate(out["samples"]):
            pred = decode_triplets(sample_out, with_confidence=False)
            pred_all.append(pred)
            gold_all.append(batch["gold_triplets"][i])

    avg_loss = float(np.mean(losses)) if losses else 0.0
    return pred_all, gold_all, avg_loss


@torch.no_grad()
def evaluate_model(model, dataloader, device, tau: float, train_cfg: TrainingConfig) -> Dict:
    model.eval()
    ce = torch.nn.CrossEntropyLoss()
    focal = FocalLoss(alpha=train_cfg.focal_alpha, gamma=train_cfg.focal_gamma)

    pred_all, gold_all, losses = [], [], []

    for batch in tqdm(dataloader, desc="Validation", leave=False):
        batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

        out = model(batch, tau=tau)
        loss, _, _ = compute_aste_loss(out, batch, train_cfg, ce, focal)
        losses.append(float(loss.item()))

        for i, sample_out in enumerate(out["samples"]):
            pred_all.append(decode_triplets(sample_out, with_confidence=False))
            gold_all.append(batch["gold_triplets"][i])

    metrics = exact_match_scores(pred_all, gold_all)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    metrics.update(error_analysis(pred_all, gold_all))
    return metrics


@torch.no_grad()
def tune_tau(model, dataloader, device, train_cfg: TrainingConfig) -> Tuple[float, Dict]:
    candidates = np.linspace(train_cfg.tau_search_min, train_cfg.tau_search_max, train_cfg.tau_search_steps)
    best_tau = float(candidates[0])
    best_metrics = {"f1": -1.0}

    for tau in candidates:
        metrics = evaluate_model(model, dataloader, device, tau=float(tau), train_cfg=train_cfg)
        if metrics["f1"] > best_metrics["f1"]:
            best_tau = float(tau)
            best_metrics = metrics

    return best_tau, best_metrics
