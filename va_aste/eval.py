from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import VAConfig, VATrainConfig
from .losses import batch_loss


TripletVA = Tuple[Tuple[int, int], Tuple[int, int], float, float]


def decode_predictions(sample_out: Dict, va_cfg: VAConfig) -> List[TripletVA]:
    idx = sample_out["pair_indices"]
    if idx.numel() == 0:
        return []
    sel = torch.sigmoid(sample_out["selection_logits"])
    va = sample_out["va_fused"]
    spans = sample_out["spans"]

    out = []
    for i in range(idx.size(0)):
        if float(sel[i].item()) < va_cfg.selection_threshold:
            continue
        ai, oi = idx[i].tolist()
        a_span = tuple(int(x) for x in spans[ai].tolist())
        o_span = tuple(int(x) for x in spans[oi].tolist())
        v = float(torch.clamp(va[i, 0], 1.0, 9.0).item())
        a = float(torch.clamp(va[i, 1], 1.0, 9.0).item())
        out.append((a_span, o_span, v, a))
    return out


def _exact_match(pred: TripletVA, gold: TripletVA, va_tol: float = 0.5):
    return pred[0] == gold[0] and pred[1] == gold[1] and abs(pred[2] - gold[2]) <= va_tol and abs(pred[3] - gold[3]) <= va_tol


def compute_metrics(pred_all: List[List[TripletVA]], gold_all: List[List[TripletVA]], va_tol: float = 0.5):
    correct, total_p, total_g = 0, 0, 0
    abs_err_v, abs_err_a = [], []
    sq_err_v, sq_err_a = [], []

    for preds, golds in zip(pred_all, gold_all):
        total_p += len(preds)
        total_g += len(golds)

        used = set()
        for p in preds:
            matched = False
            for j, g in enumerate(golds):
                if j in used:
                    continue
                if _exact_match(p, g, va_tol=va_tol):
                    correct += 1
                    used.add(j)
                    matched = True
                    break
            if matched:
                continue

        gold_map = {(g[0], g[1]): g for g in golds}
        for p in preds:
            g = gold_map.get((p[0], p[1]))
            if g is None:
                continue
            abs_err_v.append(abs(p[2] - g[2]))
            abs_err_a.append(abs(p[3] - g[3]))
            sq_err_v.append((p[2] - g[2]) ** 2)
            sq_err_a.append((p[3] - g[3]) ** 2)

    precision = correct / total_p if total_p else 0.0
    recall = correct / total_g if total_g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    mae_v = float(np.mean(abs_err_v)) if abs_err_v else 0.0
    mae_a = float(np.mean(abs_err_a)) if abs_err_a else 0.0
    rmse_v = float(np.sqrt(np.mean(sq_err_v))) if sq_err_v else 0.0
    rmse_a = float(np.sqrt(np.mean(sq_err_a))) if sq_err_a else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_valence": mae_v,
        "mae_arousal": mae_a,
        "rmse_valence": rmse_v,
        "rmse_arousal": rmse_a,
        "correct": correct,
        "predicted": total_p,
        "gold": total_g,
    }


@torch.no_grad()
def evaluate(model, dataloader, device, va_cfg: VAConfig, train_cfg: VATrainConfig, tau: float):
    model.eval()
    losses = []
    pred_all, gold_all = [], []

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
        out = model(batch, tau=tau)
        loss, _ = batch_loss(out, batch, train_cfg)
        losses.append(float(loss.item()))

        for i, s_out in enumerate(out["samples"]):
            pred_all.append(decode_predictions(s_out, va_cfg))
            gold_all.append(batch["gold_triplets"][i])

    metrics = compute_metrics(pred_all, gold_all, va_tol=0.5)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics
