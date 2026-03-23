import ast
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .config import ASTEConfig, TrainingConfig
from .utils import load_json

SENTIMENT2ID = {"invalid": 0, "positive": 1, "negative": 2, "neutral": 3}
ID2SENTIMENT = {v: k for k, v in SENTIMENT2ID.items()}
RAW_SENTIMENT_MAP = {"pos": "positive", "neg": "negative", "neu": "neutral"}


@dataclass
class ASTESample:
    sample_id: str
    sentence: str
    words: List[str]
    input_ids: List[int]
    attention_mask: List[int]
    word_to_token_spans: List[Tuple[int, int]]
    all_spans: torch.Tensor
    pair_labels: torch.Tensor
    gold_triplets: List[Tuple[Tuple[int, int], Tuple[int, int], int]]


def _normalize_sentiment(label: str) -> int:
    key = label.strip().lower()
    key = RAW_SENTIMENT_MAP.get(key, key)
    if key not in SENTIMENT2ID:
        raise ValueError(f"Unknown sentiment label: {label}")
    return SENTIMENT2ID[key]


def _to_span_from_indices(indices: List[int]) -> Tuple[int, int]:
    if len(indices) == 0:
        raise ValueError("Empty index list for span.")
    idx_sorted = sorted(int(x) for x in indices)
    start = idx_sorted[0]
    end = idx_sorted[-1] + 1
    return (start, end)


def _parse_triplets(raw_triplets: List[Any]) -> List[Tuple[Tuple[int, int], Tuple[int, int], int]]:
    parsed = []
    for t in raw_triplets:
        if isinstance(t, dict):
            a = t["aspect"]
            o = t["opinion"]
            s = t["sentiment"]

            if len(a) == 2 and a[1] > a[0]:
                a_span = (int(a[0]), int(a[1]))
            else:
                a_span = _to_span_from_indices(a)

            if len(o) == 2 and o[1] > o[0]:
                o_span = (int(o[0]), int(o[1]))
            else:
                o_span = _to_span_from_indices(o)
        else:
            a, o, s = t
            a_span = _to_span_from_indices(a)
            o_span = _to_span_from_indices(o)

        if a_span[1] <= a_span[0] or o_span[1] <= o_span[0]:
            raise ValueError("Span boundaries must satisfy end > start.")

        parsed.append((a_span, o_span, _normalize_sentiment(s)))
    return parsed


def load_aste_data(path: str) -> List[Dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        return load_json(path)

    if ext == ".txt":
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if "####" not in line:
                    raise ValueError(f"Invalid TXT format at line {i+1} in {path}: missing ####")

                sentence, raw_triplets = line.split("####", 1)
                triplets = ast.literal_eval(raw_triplets)
                rec_triplets = []
                for a_idx, o_idx, s in triplets:
                    a_span = _to_span_from_indices(list(a_idx))
                    o_span = _to_span_from_indices(list(o_idx))
                    rec_triplets.append(
                        {
                            "aspect": [a_span[0], a_span[1]],
                            "opinion": [o_span[0], o_span[1]],
                            "sentiment": str(s),
                        }
                    )
                records.append(
                    {
                        "id": f"{os.path.basename(path)}-{i}",
                        "sentence": sentence.strip(),
                        "triplets": rec_triplets,
                    }
                )
        return records

    raise ValueError(f"Unsupported dataset extension for {path}. Use .json or .txt")


def vectorized_spans(num_words: int, max_span_len: int) -> torch.Tensor:
    if num_words <= 0:
        return torch.zeros((0, 2), dtype=torch.long)

    starts = torch.arange(num_words).unsqueeze(1)
    ends = torch.arange(1, num_words + 1).unsqueeze(0)
    valid = (ends > starts) & ((ends - starts) <= max_span_len)
    start_idx, end_idx = valid.nonzero(as_tuple=True)
    return torch.stack([start_idx, end_idx + 1], dim=-1)


class ASTEDataset(Dataset):
    def __init__(
        self,
        path: Optional[str],
        tokenizer_name: str,
        max_seq_len: int,
        max_span_len: int,
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.path = path or "in-memory"
        self.max_span_len = max_span_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        raw_records = records if records is not None else load_aste_data(path)
        self.samples = self._build_samples(raw_records, max_seq_len)

    def _build_samples(self, raw_data: List[Dict[str, Any]], max_seq_len: int) -> List[ASTESample]:
        out = []
        for i, ex in enumerate(raw_data):
            sentence = ex["sentence"].strip()
            words = sentence.split()
            triplets = _parse_triplets(ex.get("triplets", []))

            tok = self.tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_seq_len,
                return_attention_mask=True,
            )

            word_ids = tok.word_ids()
            word_to_token_spans = []
            for wid in range(len(words)):
                positions = [idx for idx, x in enumerate(word_ids) if x == wid]
                if not positions:
                    word_to_token_spans.append((-1, -1))
                else:
                    word_to_token_spans.append((positions[0], positions[-1] + 1))

            all_spans = vectorized_spans(len(words), self.max_span_len)
            span_to_idx = {(int(s), int(e)): idx for idx, (s, e) in enumerate(all_spans.tolist())}

            pair_labels = torch.zeros((len(all_spans), len(all_spans)), dtype=torch.long)
            filtered_gold = []
            for a_span, o_span, s_label in triplets:
                if a_span in span_to_idx and o_span in span_to_idx:
                    ai, oi = span_to_idx[a_span], span_to_idx[o_span]
                    pair_labels[ai, oi] = s_label
                    filtered_gold.append((a_span, o_span, s_label))

            sample_id = ex.get("id", f"{self.path}-{i}")
            out.append(
                ASTESample(
                    sample_id=sample_id,
                    sentence=sentence,
                    words=words,
                    input_ids=tok["input_ids"],
                    attention_mask=tok["attention_mask"],
                    word_to_token_spans=word_to_token_spans,
                    all_spans=all_spans,
                    pair_labels=pair_labels,
                    gold_triplets=filtered_gold,
                )
            )
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "id": s.sample_id,
            "sentence": s.sentence,
            "words": s.words,
            "input_ids": torch.tensor(s.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(s.attention_mask, dtype=torch.long),
            "word_to_token_spans": s.word_to_token_spans,
            "all_spans": s.all_spans,
            "pair_labels": s.pair_labels,
            "gold_triplets": s.gold_triplets,
        }


class ASTEDataModule:
    def __init__(self, aste_cfg: ASTEConfig, train_cfg: TrainingConfig):
        self.aste_cfg = aste_cfg
        self.train_cfg = train_cfg

        train_records = load_aste_data(train_cfg.train_path)
        val_records = None
        if train_cfg.val_path and os.path.exists(train_cfg.val_path):
            val_records = load_aste_data(train_cfg.val_path)
        else:
            n = len(train_records)
            n_val = max(1, int(n * train_cfg.dev_split_ratio))
            rng = random.Random(train_cfg.seed)
            indices = list(range(n))
            rng.shuffle(indices)
            val_idx = set(indices[:n_val])
            val_records = [train_records[i] for i in sorted(val_idx)]
            train_records = [train_records[i] for i in range(n) if i not in val_idx]

        self.train_dataset = ASTEDataset(
            path=train_cfg.train_path,
            tokenizer_name=aste_cfg.encoder_name,
            max_seq_len=aste_cfg.max_seq_len,
            max_span_len=aste_cfg.max_span_len,
            records=train_records,
        )
        self.val_dataset = ASTEDataset(
            path=train_cfg.val_path,
            tokenizer_name=aste_cfg.encoder_name,
            max_seq_len=aste_cfg.max_seq_len,
            max_span_len=aste_cfg.max_span_len,
            records=val_records,
        )
        self.test_dataset = ASTEDataset(
            path=train_cfg.test_path,
            tokenizer_name=aste_cfg.encoder_name,
            max_seq_len=aste_cfg.max_seq_len,
            max_span_len=aste_cfg.max_span_len,
        )

        self.cross_domain_test_dataset = None
        if train_cfg.cross_domain_test_path:
            self.cross_domain_test_dataset = ASTEDataset(
                path=train_cfg.cross_domain_test_path,
                tokenizer_name=aste_cfg.encoder_name,
                max_seq_len=aste_cfg.max_seq_len,
                max_span_len=aste_cfg.max_span_len,
            )

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            "sentences": [x["sentence"] for x in batch],
            "words": [x["words"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "word_to_token_spans": [x["word_to_token_spans"] for x in batch],
            "all_spans": [x["all_spans"] for x in batch],
            "pair_labels": [x["pair_labels"] for x in batch],
            "gold_triplets": [x["gold_triplets"] for x in batch],
        }

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.train_cfg.eval_batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.train_cfg.eval_batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
            collate_fn=self.collate_fn,
        )

    def cross_domain_test_dataloader(self):
        if self.cross_domain_test_dataset is None:
            return None
        return DataLoader(
            self.cross_domain_test_dataset,
            batch_size=self.train_cfg.eval_batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            pin_memory=self.train_cfg.pin_memory,
            collate_fn=self.collate_fn,
        )
