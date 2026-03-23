import argparse

import torch

from .config import ASTEConfig, TrainingConfig
from .data import ASTEDataModule
from .evaluate import evaluate_model
from .model import ASTETransformerModel
from .utils import dump_json, get_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test_path", required=True)
    p.add_argument("--val_path", default="data/dev_triplets.txt")
    p.add_argument("--train_path", default="data/train_triplets.txt")
    p.add_argument("--cross_domain_test_path", default=None)
    p.add_argument("--encoder_name", default="bhadresh-savani/distilbert-base-uncased-emotion")
    p.add_argument("--max_span_len", type=int, default=5)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default="outputs/test_eval.json")
    return p.parse_args()


def main():
    args = parse_args()

    aste_cfg = ASTEConfig(
        encoder_name=args.encoder_name,
        max_span_len=args.max_span_len,
        max_seq_len=args.max_seq_len,
    )
    train_cfg = TrainingConfig(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        cross_domain_test_path=args.cross_domain_test_path,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )

    data = ASTEDataModule(aste_cfg, train_cfg)
    device = get_device(args.device)

    model = ASTETransformerModel(aste_cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    tau = float(ckpt.get("tau", aste_cfg.tau))

    metrics = {
        "test": evaluate_model(model, data.test_dataloader(), device, tau=tau, train_cfg=train_cfg)
    }

    cross_dl = data.cross_domain_test_dataloader()
    if cross_dl is not None:
        metrics["cross_domain"] = evaluate_model(model, cross_dl, device, tau=tau, train_cfg=train_cfg)

    print(metrics)
    dump_json(metrics, args.out)


if __name__ == "__main__":
    main()
