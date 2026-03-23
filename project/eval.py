import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .config import ModelConfig, TrainConfig
from .utils import va_to_str


TripletPrediction = Tuple[Tuple[int, int], Tuple[int, int], float, float]


def decode_triplets(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    model_cfg: ModelConfig,
) -> List[List[TripletPrediction]]:
    batch_size = outputs["top_pair_scores"].size(0)
    predictions: List[List[TripletPrediction]] = [[] for _ in range(batch_size)]

    pair_probs = torch.sigmoid(outputs["top_pair_scores"])
    aspect_indices = outputs["aspect_indices"]
    opinion_indices = outputs["opinion_indices"]
    pair_mask = outputs["top_pair_mask"]
    spans = outputs["spans"]
    va_values = outputs["va_final"]

    for batch_index in range(batch_size):
        keep = pair_mask[batch_index] & (pair_probs[batch_index] >= model_cfg.selection_threshold)
        for local_index in keep.nonzero(as_tuple=False).flatten().tolist():
            aspect_span = tuple(int(x) for x in spans[batch_index, aspect_indices[batch_index, local_index]].tolist())
            opinion_span = tuple(int(x) for x in spans[batch_index, opinion_indices[batch_index, local_index]].tolist())
            valence = float(va_values[batch_index, local_index, 0].item())
            arousal = float(va_values[batch_index, local_index, 1].item())
            predictions[batch_index].append((aspect_span, opinion_span, valence, arousal))

    return predictions


def exact_match(prediction: TripletPrediction, gold: TripletPrediction, tolerance: float) -> bool:
    return (
        prediction[0] == gold[0]
        and prediction[1] == gold[1]
        and abs(prediction[2] - gold[2]) <= tolerance
        and abs(prediction[3] - gold[3]) <= tolerance
    )


def compute_metrics(
    predictions: Sequence[Sequence[TripletPrediction]],
    golds: Sequence[Sequence[TripletPrediction]],
    tolerance: float,
) -> Dict[str, float]:
    correct = 0
    predicted_total = 0
    gold_total = 0
    absolute_valence: List[float] = []
    absolute_arousal: List[float] = []
    squared_valence: List[float] = []
    squared_arousal: List[float] = []

    for sample_predictions, sample_golds in zip(predictions, golds):
        predicted_total += len(sample_predictions)
        gold_total += len(sample_golds)

        used_gold = set()
        for prediction in sample_predictions:
            for gold_index, gold in enumerate(sample_golds):
                if gold_index in used_gold:
                    continue
                if exact_match(prediction, gold, tolerance):
                    correct += 1
                    used_gold.add(gold_index)
                    break

        gold_map = {(gold[0], gold[1]): gold for gold in sample_golds}
        for prediction in sample_predictions:
            gold = gold_map.get((prediction[0], prediction[1]))
            if gold is None:
                continue
            absolute_valence.append(abs(prediction[2] - gold[2]))
            absolute_arousal.append(abs(prediction[3] - gold[3]))
            squared_valence.append((prediction[2] - gold[2]) ** 2)
            squared_arousal.append((prediction[3] - gold[3]) ** 2)

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_valence": float(np.mean(absolute_valence)) if absolute_valence else 0.0,
        "mae_arousal": float(np.mean(absolute_arousal)) if absolute_arousal else 0.0,
        "rmse_valence": float(np.sqrt(np.mean(squared_valence))) if squared_valence else 0.0,
        "rmse_arousal": float(np.sqrt(np.mean(squared_arousal))) if squared_arousal else 0.0,
        "correct": correct,
        "predicted": predicted_total,
        "gold": gold_total,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    loss_fn,
) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    all_predictions: List[List[TripletPrediction]] = []
    all_golds: List[List[TripletPrediction]] = []

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

        outputs = model(batch)
        loss, _ = loss_fn(outputs, batch)
        losses.append(float(loss.item()))
        all_predictions.extend(decode_triplets(outputs, batch, model_cfg))
        all_golds.extend(batch["gold_triplets"])

    metrics = compute_metrics(all_predictions, all_golds, tolerance=train_cfg.va_tolerance)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def write_jsonl_predictions(
    output_path: str,
    ids: Sequence[str],
    words_batch: Sequence[Sequence[str]],
    predictions: Sequence[Sequence[TripletPrediction]],
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for sample_id, words, sample_predictions in zip(ids, words_batch, predictions):
            payload = {
                "ID": sample_id,
                "Triplet": [
                    {
                        "Aspect": " ".join(words[item[0][0] : item[0][1]]),
                        "Opinion": " ".join(words[item[1][0] : item[1][1]]),
                        "VA": va_to_str(item[2], item[3]),
                    }
                    for item in sample_predictions
                ],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
