import ast
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .config import VAConfig, VATrainConfig

SENTIMENT_TO_VA = {
    "POS": (7.5, 6.2),
    "NEG": (2.5, 6.6),
    "NEU": (5.0, 5.0),
    "positive": (7.5, 6.2),
    "negative": (2.5, 6.6),
    "neutral": (5.0, 5.0),
}


class NRCVADLexicon:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.table: Dict[str, Tuple[float, float]] = {}
        if path and os.path.exists(path):
            self._load(path)

    def _load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue
                word, valence, arousal = parts[0], parts[1], parts[2]
                try:
                    self.table[word.lower()] = (float(valence), float(arousal))
                except ValueError:
                    continue

    def lookup_phrase(self, words: List[str]) -> Tuple[float, float]:
        vals, arous = [], []
        for w in words:
            x = self.table.get(w.lower())
            if x is not None:
                vals.append(x[0])
                arous.append(x[1])
        if not vals:
            return (5.0, 5.0)
        return (sum(vals) / len(vals), sum(arous) / len(arous))


def _span_from_indices(indices: List[int]) -> Tuple[int, int]:
    s = min(indices)
    e = max(indices) + 1
    return int(s), int(e)


def _parse_txt_triplets(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            sent, raw = line.split("####", 1)
            triplets = ast.literal_eval(raw)
            output_triplets = []
            for a, o, s in triplets:
                a_span = _span_from_indices(list(a))
                o_span = _span_from_indices(list(o))
                va = SENTIMENT_TO_VA.get(str(s), (5.0, 5.0))
                output_triplets.append({
                    "aspect": [a_span[0], a_span[1]],
                    "opinion": [o_span[0], o_span[1]],
                    "va": [float(va[0]), float(va[1])],
                })
            records.append({"ID": f"{os.path.basename(path)}-{i}", "Text": sent, "Triplet": output_triplets, "domain": os.path.basename(os.path.dirname(path))})
    return records


def _parse_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            records.append({"ID": ex.get("ID", str(i)), "Text": ex["Text"], "Triplet": ex.get("Triplet", []), "domain": ex.get("domain", "unknown")})
    return records


def load_records(paths: Iterable[str]) -> List[Dict[str, Any]]:
    all_records = []
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        if ext == ".txt":
            all_records.extend(_parse_txt_triplets(p))
        elif ext in {".jsonl", ".json"}:
            all_records.extend(_parse_jsonl(p))
        else:
            raise ValueError(f"Unsupported format: {p}")
    return all_records


def vectorized_spans(n_words: int, max_span_len: int) -> torch.Tensor:
    starts = torch.arange(n_words).unsqueeze(1)
    ends = torch.arange(1, n_words + 1).unsqueeze(0)
    valid = (ends > starts) & ((ends - starts) <= max_span_len)
    s_idx, e_idx = valid.nonzero(as_tuple=True)
    return torch.stack([s_idx, e_idx + 1], dim=-1)


@dataclass
class VASample:
    sid: str
    domain: str
    sentence: str
    words: List[str]
    input_ids: List[int]
    attention_mask: List[int]
    word_to_token: List[Tuple[int, int]]
    spans: torch.Tensor
    pair_valid: torch.Tensor
    pair_va: torch.Tensor
    gold_triplets: List[Tuple[Tuple[int, int], Tuple[int, int], float, float]]


class VAASTEDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], encoder_name: str, max_seq_len: int, max_span_len: int):
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.max_span_len = max_span_len
        self.samples = self._build(records, max_seq_len)

    def _build(self, records, max_seq_len):
        out = []
        for ex in records:
            sentence = ex["Text"].strip()
            words = sentence.split()
            tok = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_seq_len, return_attention_mask=True)

            word_ids = tok.word_ids()
            word_to_token = []
            for w in range(len(words)):
                pos = [i for i, v in enumerate(word_ids) if v == w]
                word_to_token.append((pos[0], pos[-1] + 1) if pos else (-1, -1))

            spans = vectorized_spans(len(words), self.max_span_len)
            span_to_idx = {(int(s), int(e)): i for i, (s, e) in enumerate(spans.tolist())}

            n = len(spans)
            pair_valid = torch.zeros((n, n), dtype=torch.float)
            pair_va = torch.zeros((n, n, 2), dtype=torch.float)
            gold = []

            for t in ex.get("Triplet", []):
                a = (int(t["aspect"][0]), int(t["aspect"][1]))
                o = (int(t["opinion"][0]), int(t["opinion"][1]))
                va = t.get("va", [5.0, 5.0])
                v, aou = float(va[0]), float(va[1])
                if a in span_to_idx and o in span_to_idx:
                    ai, oi = span_to_idx[a], span_to_idx[o]
                    pair_valid[ai, oi] = 1.0
                    pair_va[ai, oi, 0] = v
                    pair_va[ai, oi, 1] = aou
                    gold.append((a, o, v, aou))

            out.append(VASample(
                sid=ex.get("ID", "na"),
                domain=ex.get("domain", "unknown"),
                sentence=sentence,
                words=words,
                input_ids=tok["input_ids"],
                attention_mask=tok["attention_mask"],
                word_to_token=word_to_token,
                spans=spans,
                pair_valid=pair_valid,
                pair_va=pair_va,
                gold_triplets=gold,
            ))
        return out

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "id": s.sid,
            "domain": s.domain,
            "sentence": s.sentence,
            "words": s.words,
            "input_ids": torch.tensor(s.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(s.attention_mask, dtype=torch.long),
            "word_to_token": s.word_to_token,
            "spans": s.spans,
            "pair_valid": s.pair_valid,
            "pair_va": s.pair_va,
            "gold_triplets": s.gold_triplets,
        }


class VAASTEDataModule:
    def __init__(self, va_cfg: VAConfig, train_cfg: VATrainConfig):
        train_records = load_records(train_cfg.train_paths)
        dev_records = load_records(train_cfg.dev_paths)
        test_records = load_records(train_cfg.test_paths)

        self.train_ds = VAASTEDataset(train_records, va_cfg.encoder_name, va_cfg.max_seq_len, va_cfg.max_span_len)
        self.dev_ds = VAASTEDataset(dev_records, va_cfg.encoder_name, va_cfg.max_seq_len, va_cfg.max_span_len)
        self.test_ds = VAASTEDataset(test_records, va_cfg.encoder_name, va_cfg.max_seq_len, va_cfg.max_span_len)
        self.cfg = train_cfg

    @staticmethod
    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            input_ids[i, :l] = x["input_ids"]
            attention_mask[i, :l] = x["attention_mask"]
        return {
            "ids": [x["id"] for x in batch],
            "domains": [x["domain"] for x in batch],
            "sentences": [x["sentence"] for x in batch],
            "words": [x["words"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "word_to_token": [x["word_to_token"] for x in batch],
            "spans": [x["spans"] for x in batch],
            "pair_valid": [x["pair_valid"] for x in batch],
            "pair_va": [x["pair_va"] for x in batch],
            "gold_triplets": [x["gold_triplets"] for x in batch],
        }

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers, pin_memory=self.cfg.pin_memory, collate_fn=self.collate_fn)

    def dev_dataloader(self):
        return DataLoader(self.dev_ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=self.cfg.num_workers, pin_memory=self.cfg.pin_memory, collate_fn=self.collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=self.cfg.num_workers, pin_memory=self.cfg.pin_memory, collate_fn=self.collate_fn)
