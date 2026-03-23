import argparse
from typing import Dict, List

import torch
from transformers import AutoTokenizer

from .config import ASTEConfig
from .data import ID2SENTIMENT, vectorized_spans
from .metrics import decode_triplets
from .model import ASTETransformerModel
from .utils import get_device


class ASTEPredictor:
    def __init__(self, checkpoint_path: str, aste_cfg: ASTEConfig, device: str = "cuda"):
        self.device = get_device(device)
        self.model = ASTETransformerModel(aste_cfg).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.tau = float(ckpt.get("tau", aste_cfg.tau))
        self.tokenizer = AutoTokenizer.from_pretrained(aste_cfg.encoder_name)
        self.aste_cfg = aste_cfg

    def _build_batch(self, sentence: str) -> Dict:
        words = sentence.strip().split()
        tok = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.aste_cfg.max_seq_len,
            return_attention_mask=True,
        )
        word_ids = tok.word_ids()
        word_to_token = []
        for wid in range(len(words)):
            pos = [i for i, x in enumerate(word_ids) if x == wid]
            if not pos:
                word_to_token.append((-1, -1))
            else:
                word_to_token.append((pos[0], pos[-1] + 1))

        return {
            "ids": ["inference"],
            "sentences": [sentence],
            "words": [words],
            "input_ids": torch.tensor([tok["input_ids"]], dtype=torch.long),
            "attention_mask": torch.tensor([tok["attention_mask"]], dtype=torch.long),
            "word_to_token_spans": [word_to_token],
            "all_spans": [vectorized_spans(len(words), self.aste_cfg.max_span_len)],
            "pair_labels": [torch.zeros((1, 1), dtype=torch.long)],
            "gold_triplets": [[]],
        }

    @torch.no_grad()
    def predict(self, sentence: str) -> List[Dict]:
        batch = self._build_batch(sentence)
        batch["input_ids"] = batch["input_ids"].to(self.device)
        batch["attention_mask"] = batch["attention_mask"].to(self.device)

        out = self.model(batch, tau=self.tau)
        preds = decode_triplets(out["samples"][0], with_confidence=True)

        pretty = []
        words = batch["words"][0]
        for a_span, o_span, s_id, conf in preds:
            a_text = " ".join(words[a_span[0]:a_span[1]])
            o_text = " ".join(words[o_span[0]:o_span[1]])
            pretty.append(
                {
                    "aspect_span": a_span,
                    "opinion_span": o_span,
                    "aspect": a_text,
                    "opinion": o_text,
                    "sentiment": ID2SENTIMENT[s_id].capitalize(),
                    "confidence": round(conf, 4),
                }
            )

        return pretty


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sentence", required=True)
    p.add_argument("--encoder_name", default="bhadresh-savani/distilbert-base-uncased-emotion")
    p.add_argument("--max_span_len", type=int, default=5)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = ASTEConfig(
        encoder_name=args.encoder_name,
        max_span_len=args.max_span_len,
        max_seq_len=args.max_seq_len,
    )
    predictor = ASTEPredictor(args.checkpoint, cfg, device=args.device)
    results = predictor.predict(args.sentence)
    print(results)


if __name__ == "__main__":
    main()
