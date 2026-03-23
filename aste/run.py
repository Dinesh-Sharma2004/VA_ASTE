import argparse
import os

import torch
import yaml

from .config import ASTEConfig, TrainingConfig
from .data import ASTEDataModule
from .evaluate import evaluate_model
from .inference import ASTEPredictor
from .model import ASTETransformerModel
from .train import train_loop
from .utils import dump_json, get_device


def _load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_cfg(cfg_dict):
    model_cfg = ASTEConfig(**cfg_dict.get("model", {}))
    train_cfg = TrainingConfig(**cfg_dict.get("training", {}))
    return model_cfg, train_cfg


def _run_test(model_cfg: ASTEConfig, train_cfg: TrainingConfig, checkpoint: str, out_path: str):
    data = ASTEDataModule(model_cfg, train_cfg)
    device = get_device(train_cfg.device)

    model = ASTETransformerModel(model_cfg).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    tau = float(ckpt.get("tau", model_cfg.tau))

    metrics = {
        "test": evaluate_model(model, data.test_dataloader(), device, tau=tau, train_cfg=train_cfg)
    }
    cross_dl = data.cross_domain_test_dataloader()
    if cross_dl is not None:
        metrics["cross_domain"] = evaluate_model(model, cross_dl, device, tau=tau, train_cfg=train_cfg)

    print(metrics)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        dump_json(metrics, out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--mode", choices=["train", "test", "infer"], default="train")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--sentence", default="")
    p.add_argument("--out", default="outputs/test_eval.json")
    args = p.parse_args()

    cfg_dict = _load_config(args.config)
    model_cfg, train_cfg = _build_cfg(cfg_dict)

    if args.mode == "train":
        train_loop(model_cfg, train_cfg)
        return

    ckpt = args.checkpoint or os.path.join(train_cfg.output_dir, "best_model.pt")
    if args.mode == "test":
        _run_test(model_cfg, train_cfg, ckpt, args.out)
        return

    predictor = ASTEPredictor(ckpt, model_cfg, device=train_cfg.device)
    sentence = args.sentence or "The room was fine but the staff was rude"
    print(predictor.predict(sentence))


if __name__ == "__main__":
    main()
