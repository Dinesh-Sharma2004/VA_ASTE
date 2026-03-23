from typing import Dict, List, Tuple

import torch

from .data import ID2SENTIMENT

Triplet = Tuple[Tuple[int, int], Tuple[int, int], int]


def decode_triplets(
    sample_out: Dict,
    with_confidence: bool = False,
) -> List:
    logits = sample_out["pair_logits"]
    pair_indices = sample_out["pair_indices"]
    spans = sample_out["spans"]

    if logits.numel() == 0:
        return []

    probs = torch.softmax(logits, dim=-1)
    labels = probs.argmax(dim=-1)

    preds = []
    for i in range(labels.size(0)):
        lbl = int(labels[i].item())
        if lbl == 0:
            continue
        a_idx = int(pair_indices[i, 0].item())
        o_idx = int(pair_indices[i, 1].item())
        a_span = tuple(int(x) for x in spans[a_idx].tolist())
        o_span = tuple(int(x) for x in spans[o_idx].tolist())
        conf = float(probs[i, lbl].item())
        if with_confidence:
            preds.append((a_span, o_span, lbl, conf))
        else:
            preds.append((a_span, o_span, lbl))
    return preds


def exact_match_scores(predictions: List[List[Triplet]], gold: List[List[Triplet]]) -> Dict[str, float]:
    correct = 0
    total_pred = 0
    total_gold = 0

    for pred_list, gold_list in zip(predictions, gold):
        pset = set(pred_list)
        gset = set(gold_list)
        correct += len(pset & gset)
        total_pred += len(pset)
        total_gold += len(gset)

    precision = correct / total_pred if total_pred > 0 else 0.0
    recall = correct / total_gold if total_gold > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct": correct,
        "predicted": total_pred,
        "gold": total_gold,
    }


def error_analysis(predictions: List[List[Triplet]], gold: List[List[Triplet]]) -> Dict[str, float]:
    span_correct = 0
    pair_correct = 0
    class_correct = 0
    total_gold = 0

    for pred, tgt in zip(predictions, gold):
        pred_span = set([(a, o) for a, o, _ in pred])
        tgt_span = set([(a, o) for a, o, _ in tgt])
        pred_aspect = set([a for a, _, _ in pred])
        pred_opinion = set([o for _, o, _ in pred])
        tgt_aspect = set([a for a, _, _ in tgt])
        tgt_opinion = set([o for _, o, _ in tgt])

        span_correct += len(pred_aspect & tgt_aspect) + len(pred_opinion & tgt_opinion)
        pair_correct += len(pred_span & tgt_span)

        pfull = set(pred)
        tfull = set(tgt)
        class_correct += len(pfull & tfull)
        total_gold += len(tgt)

    denom = max(total_gold, 1)
    return {
        "span_accuracy_proxy": span_correct / (2 * denom),
        "pair_matching_accuracy": pair_correct / denom,
        "triplet_classification_accuracy": class_correct / denom,
    }


def readable_triplets(triplets: List[Tuple]) -> List[Tuple[str, str, str, float]]:
    out = []
    for t in triplets:
        if len(t) == 4:
            a, o, s, c = t
        else:
            a, o, s = t
            c = 1.0
        out.append((f"{a[0]}:{a[1]}", f"{o[0]}:{o[1]}", ID2SENTIMENT.get(s, "invalid"), c))
    return out
