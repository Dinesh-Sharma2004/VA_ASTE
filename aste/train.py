import argparse
import os
from typing import Dict

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import ASTEConfig, RuntimeState, TrainingConfig
from .data import ASTEDataModule
from .evaluate import evaluate_model
from .losses import FocalLoss, compute_aste_loss
from .model import ASTETransformerModel
from .utils import dump_json, ensure_dir, get_device, set_seed
from .visualization import plot_training_curves


def _move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
    batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
    return batch


def _unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def save_checkpoint(model, optimizer, scheduler, state: RuntimeState, tau: float, out_path: str):
    ckpt = {
        "model_state": _unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "runtime_state": state.__dict__,
        "tau": tau,
    }
    torch.save(ckpt, out_path)


def train_loop(aste_cfg: ASTEConfig, train_cfg: TrainingConfig):
    ensure_dir(train_cfg.output_dir)
    set_seed(train_cfg.seed)

    device = get_device(train_cfg.device)
    data = ASTEDataModule(aste_cfg, train_cfg)

    model = ASTETransformerModel(aste_cfg).to(device)
    if train_cfg.use_data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    train_loader = data.train_dataloader()
    total_steps = train_cfg.epochs * max(len(train_loader), 1)
    warmup_steps = int(train_cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    ce_loss_fn = torch.nn.CrossEntropyLoss()
    focal_loss_fn = FocalLoss(alpha=train_cfg.focal_alpha, gamma=train_cfg.focal_gamma)

    scaler = GradScaler(enabled=train_cfg.use_amp and device.type == "cuda")

    state = RuntimeState()
    best_tau = aste_cfg.tau
    patience = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg.epochs}")
        for batch in pbar:
            batch = _move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=train_cfg.use_amp and device.type == "cuda"):
                out = model(batch, tau=best_tau)
                loss, logs, _ = compute_aste_loss(out, batch, train_cfg, ce_loss_fn, focal_loss_fn)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            state.global_step += 1
            train_losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{loss.item():.4f}", ce=f"{logs['ce']:.3f}")

        avg_train_loss = float(np.mean(train_losses)) if train_losses else 0.0

        tau_candidates = np.linspace(train_cfg.tau_search_min, train_cfg.tau_search_max, train_cfg.tau_search_steps)
        tau_records = []
        best_metrics = None

        for tau in tau_candidates:
            m = evaluate_model(model, data.val_dataloader(), device, tau=float(tau), train_cfg=train_cfg)
            tau_records.append({"tau": float(tau), **m})
            if best_metrics is None or m["f1"] > best_metrics["f1"]:
                best_metrics = m
                best_tau = float(tau)

        state.history["train_loss"].append(avg_train_loss)
        state.history["val_loss"].append(best_metrics["loss"])
        state.history["val_precision"].append(best_metrics["precision"])
        state.history["val_recall"].append(best_metrics["recall"])
        state.history["val_f1"].append(best_metrics["f1"])
        state.history["tau"].append(best_tau)

        print(
            f"Epoch={epoch} train_loss={avg_train_loss:.4f} val_loss={best_metrics['loss']:.4f} "
            f"P={best_metrics['precision']:.4f} R={best_metrics['recall']:.4f} "
            f"F1={best_metrics['f1']:.4f} tau={best_tau:.3f}"
        )

        if best_metrics["f1"] > state.best_val_f1:
            state.best_val_f1 = best_metrics["f1"]
            state.best_epoch = epoch
            patience = 0
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                state,
                tau=best_tau,
                out_path=os.path.join(train_cfg.output_dir, "best_model.pt"),
            )
            dump_json(
                {"records": tau_records},
                os.path.join(train_cfg.output_dir, "tau_search_epoch_best.json"),
            )
        else:
            patience += 1

        if patience >= train_cfg.early_stop_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    dump_json(state.history, os.path.join(train_cfg.output_dir, "history.json"))
    plot_training_curves(state.history, os.path.join(train_cfg.output_dir, "training_curves.png"))

    best_ckpt = torch.load(os.path.join(train_cfg.output_dir, "best_model.pt"), map_location=device)
    _unwrap_model(model).load_state_dict(best_ckpt["model_state"])
    best_tau = float(best_ckpt.get("tau", aste_cfg.tau))

    test_metrics = evaluate_model(model, data.test_dataloader(), device, tau=best_tau, train_cfg=train_cfg)
    print(f"Test metrics @tau={best_tau:.3f}: {test_metrics}")
    dump_json(test_metrics, os.path.join(train_cfg.output_dir, "test_metrics.json"))

    cross_dl = data.cross_domain_test_dataloader()
    if cross_dl is not None:
        cross_metrics = evaluate_model(model, cross_dl, device, tau=best_tau, train_cfg=train_cfg)
        print(f"Cross-domain test @tau={best_tau:.3f}: {cross_metrics}")
        dump_json(cross_metrics, os.path.join(train_cfg.output_dir, "cross_domain_metrics.json"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default="data/train_triplets.txt")
    parser.add_argument("--val_path", type=str, default="data/dev_triplets.txt")
    parser.add_argument("--test_path", type=str, default="data/test_triplets.txt")
    parser.add_argument("--cross_domain_test_path", type=str, default=None)
    parser.add_argument("--encoder_name", type=str, default="bhadresh-savani/distilbert-base-uncased-emotion")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_span_len", type=int, default=5)
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_data_parallel", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    aste_cfg = ASTEConfig(
        encoder_name=args.encoder_name,
        max_seq_len=args.max_seq_len,
        max_span_len=args.max_span_len,
    )

    train_cfg = TrainingConfig(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        cross_domain_test_path=args.cross_domain_test_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        num_workers=args.num_workers,
        device=args.device,
        use_amp=not args.no_amp,
        use_data_parallel=not args.no_data_parallel,
    )

    train_loop(aste_cfg, train_cfg)


if __name__ == "__main__":
    main()
