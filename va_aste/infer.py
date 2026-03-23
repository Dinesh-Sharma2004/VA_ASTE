import argparse
import json

import torch

from .config import VAConfig
from .dataset import NRCVADLexicon, VAASTEDataset
from .eval import decode_predictions
from .model import VAASTEModel


def build_record(text: str, sid: str = "infer-1"):
    return [{"ID": sid, "Text": text, "Triplet": [], "domain": "inference"}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--id", default="infer-1")
    p.add_argument("--nrc_vad_path", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    va_cfg = VAConfig(**ckpt.get("va_cfg", {}))

    lexicon = NRCVADLexicon(args.nrc_vad_path)
    model = VAASTEModel(va_cfg, lexicon).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = VAASTEDataset(build_record(args.text, args.id), va_cfg.encoder_name, va_cfg.max_seq_len, va_cfg.max_span_len)
    batch = VAASTEDataset.__getitem__(ds, 0)
    collated = {
        "ids": [batch["id"]],
        "domains": [batch["domain"]],
        "sentences": [batch["sentence"]],
        "words": [batch["words"]],
        "input_ids": batch["input_ids"].unsqueeze(0).to(device),
        "attention_mask": batch["attention_mask"].unsqueeze(0).to(device),
        "word_to_token": [batch["word_to_token"]],
        "spans": [batch["spans"]],
        "pair_valid": [batch["pair_valid"]],
        "pair_va": [batch["pair_va"]],
        "gold_triplets": [[]],
    }

    with torch.no_grad():
        out = model(collated, tau=float(ckpt.get("tau", va_cfg.tau)))
    preds = decode_predictions(out["samples"][0], va_cfg)

    words = batch["words"]
    triplets = []
    for asp, opi, v, a in preds:
        triplets.append({
            "Aspect": " ".join(words[asp[0]:asp[1]]),
            "Opinion": " ".join(words[opi[0]:opi[1]]),
            "VA": f"{v:.2f}#{a:.2f}",
        })

    print(json.dumps({"ID": args.id, "Triplet": triplets}, indent=2))


if __name__ == "__main__":
    main()
