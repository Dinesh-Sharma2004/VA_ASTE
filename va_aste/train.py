import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import VAConfig, VATrainConfig
from .dataset import NRCVADLexicon, VAASTEDataModule
from .eval import evaluate
from .losses import batch_loss
from .model import VAASTEModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str):
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def plot_history(hist, out_dir):
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, hist["train_loss"], label="train_loss")
    plt.plot(epochs, hist["dev_loss"], label="dev_loss")
    plt.legend(); plt.title("Loss")
    plt.subplot(1, 3, 2)
    plt.plot(epochs, hist["dev_f1"], label="F1")
    plt.legend(); plt.title("F1")
    plt.subplot(1, 3, 3)
    plt.plot(epochs, hist["dev_mae"], label="MAE")
    plt.legend(); plt.title("MAE")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curves.png"), dpi=200)
    plt.close()


def train(va_cfg: VAConfig, tr_cfg: VATrainConfig):
    os.makedirs(tr_cfg.output_dir, exist_ok=True)
    set_seed(tr_cfg.seed)
    device = get_device(tr_cfg.device)

    lexicon = NRCVADLexicon(tr_cfg.nrc_vad_path)
    data = VAASTEDataModule(va_cfg, tr_cfg)

    model = VAASTEModel(va_cfg, lexicon).to(device)
    if tr_cfg.use_data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=tr_cfg.lr, weight_decay=tr_cfg.weight_decay)
    total_steps = tr_cfg.epochs * max(1, len(data.train_dataloader()))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(tr_cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    scaler = GradScaler(enabled=tr_cfg.use_amp and device.type == "cuda")

    best = {"score": -1e9, "epoch": -1, "tau": va_cfg.tau}
    history = {"train_loss": [], "dev_loss": [], "dev_f1": [], "dev_mae": [], "tau": []}
    patience = 0

    for ep in range(1, tr_cfg.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(data.train_dataloader(), desc=f"Epoch {ep}/{tr_cfg.epochs}")

        for batch in pbar:
            batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
            batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=tr_cfg.use_amp and device.type == "cuda"):
                out = model(batch, tau=best["tau"])
                loss, logs = batch_loss(out, batch, tr_cfg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{loss.item():.4f}", mse=f"{logs['mse']:.3f}")

        tau_grid = np.linspace(tr_cfg.tau_search_min, tr_cfg.tau_search_max, tr_cfg.tau_search_steps)
        best_dev = None
        for tau in tau_grid:
            m = evaluate(model, data.dev_dataloader(), device, va_cfg, tr_cfg, tau=float(tau))
            if best_dev is None or (m["f1"] - 0.05 * (m["mae_valence"] + m["mae_arousal"])) > (
                best_dev["f1"] - 0.05 * (best_dev["mae_valence"] + best_dev["mae_arousal"])):
                best_dev = m
                best["tau"] = float(tau)

        train_loss = float(np.mean(losses)) if losses else 0.0
        mae = (best_dev["mae_valence"] + best_dev["mae_arousal"]) / 2.0
        score = best_dev["f1"] - 0.05 * (best_dev["mae_valence"] + best_dev["mae_arousal"])

        history["train_loss"].append(train_loss)
        history["dev_loss"].append(best_dev["loss"])
        history["dev_f1"].append(best_dev["f1"])
        history["dev_mae"].append(mae)
        history["tau"].append(best["tau"])

        print(f"Epoch={ep} train_loss={train_loss:.4f} dev_f1={best_dev['f1']:.4f} dev_mae={mae:.4f} tau={best['tau']:.3f}")

        if score > best["score"]:
            best["score"] = score
            best["epoch"] = ep
            patience = 0
            state = {
                "model": model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict(),
                "tau": best["tau"],
                "va_cfg": va_cfg.__dict__,
                "train_cfg": tr_cfg.__dict__,
            }
            torch.save(state, os.path.join(tr_cfg.output_dir, "best_va_aste.pt"))
            save_json(best_dev, os.path.join(tr_cfg.output_dir, "best_dev_metrics.json"))
        else:
            patience += 1

        if patience >= tr_cfg.early_stop_patience:
            print(f"Early stopping at epoch {ep}")
            break

    save_json(history, os.path.join(tr_cfg.output_dir, "history.json"))
    plot_history(history, tr_cfg.output_dir)

    ckpt = torch.load(os.path.join(tr_cfg.output_dir, "best_va_aste.pt"), map_location=device)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt["model"])

    test_metrics = evaluate(model, data.test_dataloader(), device, va_cfg, tr_cfg, tau=float(ckpt["tau"]))
    save_json(test_metrics, os.path.join(tr_cfg.output_dir, "test_metrics.json"))
    print("Test:", test_metrics)


def from_yaml(path: str):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    va_cfg = VAConfig(**cfg.get("model", {}))
    tr_cfg = VATrainConfig(**cfg.get("training", {}))
    return va_cfg, tr_cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="va_config.yaml")
    args = p.parse_args()

    va_cfg, tr_cfg = from_yaml(args.config)
    train(va_cfg, tr_cfg)


if __name__ == "__main__":
    main()
