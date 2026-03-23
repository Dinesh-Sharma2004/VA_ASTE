import argparse
import os
import random
from functools import partial
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import ModelConfig, TrainConfig
from .dataset import NRCVADLexicon, build_dataloader, load_records
from .eval import decode_triplets, evaluate, write_jsonl_predictions
from .model import VAASTEModel
from .utils import ensure_dir, get_device, load_config, save_json, serializable_config, set_seed


def split_records(
    records: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not records:
        return [], [], []

    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    test_size = max(1, int(len(records) * test_ratio))
    val_size = max(1, int(len(records) * val_ratio))

    if test_size + val_size >= len(records):
        test_size = max(1, len(records) // 10)
        val_size = max(1, len(records) // 10)

    test_indices = set(indices[:test_size])
    val_indices = set(indices[test_size : test_size + val_size])

    train_records, val_records, test_records = [], [], []
    for index, record in enumerate(records):
        if index in test_indices:
            test_records.append(record)
        elif index in val_indices:
            val_records.append(record)
        else:
            train_records.append(record)
    return train_records, val_records, test_records


def compute_pair_contrastive_loss(
    pair_scores: torch.Tensor,
    pair_targets: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    losses = []
    for batch_index in range(pair_scores.size(0)):
        sample_scores = pair_scores[batch_index][valid_pair_mask[batch_index]]
        sample_targets = pair_targets[batch_index][valid_pair_mask[batch_index]]
        positives = sample_scores[sample_targets > 0.5]
        negatives = sample_scores[sample_targets <= 0.5]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        losses.append(F.relu(margin - positives.unsqueeze(1) + negatives.unsqueeze(0)).mean())
    if not losses:
        return pair_scores.new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    train_cfg: TrainConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = outputs["va_final"].device
    pair_targets = batch["pair_valid"].to(device)
    pair_va_targets = batch["pair_va"].to(device)

    batch_indices = outputs["pair_indices"][..., 0]
    aspect_indices = outputs["aspect_indices"]
    opinion_indices = outputs["opinion_indices"]

    selected_pair_targets = pair_targets[batch_indices, aspect_indices, opinion_indices]
    selected_va_targets = pair_va_targets[batch_indices, aspect_indices, opinion_indices]

    valid_selected = outputs["top_pair_mask"]
    positive_selected = valid_selected & (selected_pair_targets > 0.5)

    if positive_selected.any():
        va_loss = F.mse_loss(outputs["va_final"][positive_selected], selected_va_targets[positive_selected])
    else:
        va_loss = outputs["va_final"].new_tensor(0.0)

    pair_loss = outputs["va_final"].new_tensor(0.0)
    if train_cfg.use_pair_bce_loss and valid_selected.any():
        pair_loss = pair_loss + F.binary_cross_entropy_with_logits(
            outputs["top_pair_scores"][valid_selected],
            selected_pair_targets[valid_selected],
        )

    if train_cfg.use_contrastive_loss:
        pair_loss = pair_loss + compute_pair_contrastive_loss(
            outputs["pair_scores"],
            pair_targets,
            outputs["valid_pair_mask"],
            margin=train_cfg.contrastive_margin,
        )

    total_loss = va_loss + train_cfg.lambda_pair * pair_loss
    logs = {
        "loss": float(total_loss.item()),
        "va_loss": float(va_loss.item()),
        "pair_loss": float(pair_loss.item()),
    }
    return total_loss, logs


def predict_dataset(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    model_cfg: ModelConfig,
) -> Tuple[List[str], List[List[str]], List[List[Tuple[Tuple[int, int], Tuple[int, int], float, float]]]]:
    model.eval()
    all_ids: List[str] = []
    all_words: List[List[str]] = []
    all_predictions: List[List[Tuple[Tuple[int, int], Tuple[int, int], float, float]]] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predict", leave=False):
            batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
            batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
            outputs = model(batch)
            all_ids.extend(batch["ids"])
            all_words.extend(batch["words"])
            all_predictions.extend(decode_triplets(outputs, batch, model_cfg))
    return all_ids, all_words, all_predictions


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
    ensure_dir(train_cfg.output_dir)
    set_seed(train_cfg.seed)
    if os.environ.get("CODEX_SANDBOX"):
        train_cfg.num_workers = 0
    torch.set_num_threads(max(1, train_cfg.cpu_num_threads))
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(8, train_cfg.cpu_num_threads)))
    device = get_device(train_cfg.device)

    if device.type != "cuda":
        train_cfg.use_amp = False

    if model_cfg.local_files_only is False and device.type != "cuda":
        model_cfg.local_files_only = True

    train_records = load_records(train_cfg.train_paths)
    dev_records = load_records(train_cfg.dev_paths) if train_cfg.dev_paths else []
    test_records = load_records(train_cfg.test_paths) if train_cfg.test_paths else []

    if not dev_records or not test_records:
        train_records, dev_records, test_records = split_records(
            train_records,
            val_ratio=train_cfg.val_ratio,
            test_ratio=train_cfg.test_ratio,
            seed=train_cfg.seed,
        )

    save_json(
        {
            "train_size": len(train_records),
            "dev_size": len(dev_records),
            "test_size": len(test_records),
        },
        os.path.join(train_cfg.output_dir, "data_split.json"),
    )

    train_loader = build_dataloader(train_records, model_cfg, train_cfg, shuffle=True, is_train=True)
    dev_loader = build_dataloader(dev_records, model_cfg, train_cfg, shuffle=False, is_train=False)
    test_loader = build_dataloader(test_records, model_cfg, train_cfg, shuffle=False, is_train=False)

    lexicon = NRCVADLexicon(train_cfg.nrc_vad_path)
    model = VAASTEModel(model_cfg, lexicon).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    total_steps = train_cfg.epochs * max(1, len(train_loader))
    warmup_steps = int(train_cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = GradScaler(enabled=train_cfg.use_amp and device.type == "cuda")

    loss_fn = partial(compute_loss, train_cfg=train_cfg)
    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_mae": []}
    best_score = -float("inf")
    best_epoch = 0
    patience = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        epoch_losses: List[float] = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg.epochs}")

        for batch in progress:
            batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
            batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=train_cfg.use_amp and device.type == "cuda"):
                outputs = model(batch)
                loss, logs = loss_fn(outputs, batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{logs['loss']:.4f}", va=f"{logs['va_loss']:.4f}", pair=f"{logs['pair_loss']:.4f}")

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        val_metrics = evaluate(model, dev_loader, device, model_cfg, train_cfg, loss_fn)
        val_mae = 0.5 * (val_metrics["mae_valence"] + val_metrics["mae_arousal"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_mae"].append(val_mae)

        score = val_metrics["f1"] - 0.05 * (val_metrics["mae_valence"] + val_metrics["mae_arousal"])
        print(
            f"Epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f} val_mae={val_mae:.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": serializable_config(model_cfg),
                "train_config": serializable_config(train_cfg),
                "best_epoch": best_epoch,
                "nrc_vad_path": train_cfg.nrc_vad_path,
            }
            torch.save(checkpoint, os.path.join(train_cfg.output_dir, "best_model.pt"))
            save_json(val_metrics, os.path.join(train_cfg.output_dir, "best_val_metrics.json"))
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    save_json(history, os.path.join(train_cfg.output_dir, "history.json"))

    checkpoint = torch.load(os.path.join(train_cfg.output_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics = evaluate(model, test_loader, device, model_cfg, train_cfg, loss_fn)
    save_json(test_metrics, os.path.join(train_cfg.output_dir, "test_metrics.json"))

    if train_cfg.save_predictions:
        ids, words, predictions = predict_dataset(model, test_loader, device, model_cfg)
        write_jsonl_predictions(
            os.path.join(train_cfg.output_dir, "test_predictions.jsonl"),
            ids,
            words,
            predictions,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="project_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg, train_cfg = load_config(args.config)
    train(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
