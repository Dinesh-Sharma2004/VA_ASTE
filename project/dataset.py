import ast
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .config import ModelConfig, TrainConfig


DEFAULT_VA = (5.0, 5.0)
SENTIMENT_TO_VA = {
    "POS": (7.5, 6.2),
    "NEG": (2.5, 6.6),
    "NEU": (5.0, 5.0),
    "positive": (7.5, 6.2),
    "negative": (2.5, 6.6),
    "neutral": (5.0, 5.0),
}


def _normalize_va(raw_va: Any) -> Tuple[float, float]:
    if isinstance(raw_va, str) and "#" in raw_va:
        left, right = raw_va.split("#", 1)
        return float(left), float(right)
    if isinstance(raw_va, (list, tuple)) and len(raw_va) >= 2:
        return float(raw_va[0]), float(raw_va[1])
    return DEFAULT_VA


def _indices_to_span(indices: List[int]) -> Tuple[int, int]:
    return int(min(indices)), int(max(indices) + 1)


def _normalize_phrase_text(value: str) -> str:
    return " ".join(str(value).strip().split())


def _find_phrase_span(words: List[str], phrase: str) -> Optional[Tuple[int, int]]:
    normalized = _normalize_phrase_text(phrase)
    if not normalized or normalized.upper() == "NULL":
        return None

    phrase_words = normalized.split()
    phrase_len = len(phrase_words)
    if phrase_len == 0 or phrase_len > len(words):
        return None

    lowered_words = [word.lower() for word in words]
    lowered_phrase = [word.lower() for word in phrase_words]

    for start in range(len(words) - phrase_len + 1):
        if lowered_words[start : start + phrase_len] == lowered_phrase:
            return start, start + phrase_len
    return None


def _parse_text_triplets(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    domain = os.path.basename(os.path.dirname(path))
    with open(path, "r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            sentence, raw_triplets = line.split("####", 1)
            triplets = ast.literal_eval(raw_triplets)
            normalized = []
            for aspect_indices, opinion_indices, sentiment in triplets:
                aspect_span = _indices_to_span(list(aspect_indices))
                opinion_span = _indices_to_span(list(opinion_indices))
                valence, arousal = SENTIMENT_TO_VA.get(str(sentiment), DEFAULT_VA)
                normalized.append(
                    {
                        "aspect": [aspect_span[0], aspect_span[1]],
                        "opinion": [opinion_span[0], opinion_span[1]],
                        "va": [float(valence), float(arousal)],
                    }
                )
            records.append(
                {
                    "ID": f"{os.path.basename(path)}-{idx}",
                    "Text": sentence,
                    "Triplet": normalized,
                    "domain": domain,
                }
            )
    return records


def _parse_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            example = json.loads(line)
            words = example["Text"].split()
            raw_triplets = example.get("Triplet", example.get("Quadruplet", []))
            triplets = []
            for triplet in raw_triplets:
                valence, arousal = _normalize_va(triplet.get("VA", triplet.get("va", DEFAULT_VA)))

                aspect_value = triplet.get("aspect", triplet.get("AspectSpan", triplet.get("Aspect", [0, 0])))
                opinion_value = triplet.get("opinion", triplet.get("OpinionSpan", triplet.get("Opinion", [0, 0])))

                if isinstance(aspect_value, str):
                    aspect_span = _find_phrase_span(words, aspect_value)
                else:
                    aspect_span = tuple(int(x) for x in aspect_value) if len(aspect_value) >= 2 else None

                if isinstance(opinion_value, str):
                    opinion_span = _find_phrase_span(words, opinion_value)
                else:
                    opinion_span = tuple(int(x) for x in opinion_value) if len(opinion_value) >= 2 else None

                # VA-ASTE extracts explicit aspect-opinion terms, so skip implicit NULL entries.
                if aspect_span is None or opinion_span is None:
                    continue

                triplets.append(
                    {
                        "aspect": [int(aspect_span[0]), int(aspect_span[1])],
                        "opinion": [int(opinion_span[0]), int(opinion_span[1])],
                        "va": [valence, arousal],
                    }
                )
            records.append(
                {
                    "ID": example.get("ID", str(idx)),
                    "Text": example["Text"],
                    "Triplet": triplets,
                    "domain": example.get("domain", "unknown"),
                }
            )
    return records


def load_records(paths: Iterable[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".txt":
            records.extend(_parse_text_triplets(path))
        elif ext in {".jsonl", ".json"}:
            records.extend(_parse_jsonl(path))
        else:
            raise ValueError(f"Unsupported input format: {path}")
    return records


def vectorized_spans(word_lengths: torch.Tensor, max_span_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size = word_lengths.size(0)
    max_words = int(word_lengths.max().item()) if batch_size > 0 else 0

    starts = torch.arange(max_words).view(1, max_words, 1).expand(batch_size, -1, max_span_len)
    span_lens = torch.arange(1, max_span_len + 1).view(1, 1, max_span_len).expand(batch_size, max_words, -1)
    ends = starts + span_lens
    valid = ends <= word_lengths.view(-1, 1, 1)

    spans = torch.stack([starts.reshape(batch_size, -1), ends.reshape(batch_size, -1)], dim=-1)
    span_valid = valid.reshape(batch_size, -1)
    return spans, span_valid


class NRCVADLexicon:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.table: Dict[str, Tuple[float, float]] = {}
        if path and os.path.exists(path):
            self._load(path)

    def _load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as handle:
            _ = handle.readline()
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                try:
                    self.table[parts[0].lower()] = (float(parts[1]), float(parts[2]))
                except ValueError:
                    continue

    def lookup(self, words: List[str]) -> Tuple[float, float]:
        values = [self.table[word.lower()] for word in words if word.lower() in self.table]
        if not values:
            return DEFAULT_VA
        valence = sum(item[0] for item in values) / len(values)
        arousal = sum(item[1] for item in values) / len(values)
        return float(valence), float(arousal)

    def lookup_batch(self, opinion_terms: List[List[str]]) -> torch.Tensor:
        values = [self.lookup(words) for words in opinion_terms]
        if not values:
            return torch.zeros((0, 2), dtype=torch.float)
        return torch.tensor(values, dtype=torch.float)


@dataclass
class Example:
    sid: str
    text: str
    words: List[str]
    domain: str
    triplets: List[Tuple[Tuple[int, int], Tuple[int, int], float, float]]


class VAASTEDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]]):
        self.examples: List[Example] = []
        for record in records:
            words = record["Text"].split()
            triplets = []
            for triplet in record.get("Triplet", []):
                aspect = tuple(int(x) for x in triplet["aspect"])
                opinion = tuple(int(x) for x in triplet["opinion"])
                valence, arousal = _normalize_va(triplet.get("va", DEFAULT_VA))
                triplets.append((aspect, opinion, valence, arousal))
            self.examples.append(
                Example(
                    sid=record.get("ID", "unknown"),
                    text=record["Text"],
                    words=words,
                    domain=record.get("domain", "unknown"),
                    triplets=triplets,
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]


class Collator:
    def __init__(self, model_cfg: ModelConfig):
        self.model_cfg = model_cfg
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_cfg.encoder_name,
            local_files_only=model_cfg.local_files_only,
        )

    def __call__(self, batch: List[Example]) -> Dict[str, Any]:
        words_batch = [item.words for item in batch]
        encoding = self.tokenizer(
            words_batch,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=self.model_cfg.max_seq_len,
            return_tensors="pt",
        )

        word_lengths = torch.tensor([len(item.words) for item in batch], dtype=torch.long)
        spans, span_valid = vectorized_spans(word_lengths, self.model_cfg.max_span_len)
        batch_size, span_count = spans.shape[:2]

        word_ids = [encoding.word_ids(batch_index=i) for i in range(batch_size)]
        word_to_token: List[List[Tuple[int, int]]] = []
        for sample_word_ids, words in zip(word_ids, words_batch):
            mapping: List[Tuple[int, int]] = []
            for word_index in range(len(words)):
                token_positions = [pos for pos, idx in enumerate(sample_word_ids) if idx == word_index]
                mapping.append((token_positions[0], token_positions[-1] + 1) if token_positions else (-1, -1))
            word_to_token.append(mapping)

        pair_valid = torch.zeros((batch_size, span_count, span_count), dtype=torch.float)
        pair_va = torch.zeros((batch_size, span_count, span_count, 2), dtype=torch.float)

        for batch_index, item in enumerate(batch):
            span_to_index = {
                (int(spans[batch_index, idx, 0].item()), int(spans[batch_index, idx, 1].item())): idx
                for idx in range(span_count)
                if bool(span_valid[batch_index, idx])
            }
            for aspect, opinion, valence, arousal in item.triplets:
                if aspect in span_to_index and opinion in span_to_index:
                    aspect_index = span_to_index[aspect]
                    opinion_index = span_to_index[opinion]
                    pair_valid[batch_index, aspect_index, opinion_index] = 1.0
                    pair_va[batch_index, aspect_index, opinion_index, 0] = valence
                    pair_va[batch_index, aspect_index, opinion_index, 1] = arousal

        return {
            "ids": [item.sid for item in batch],
            "domains": [item.domain for item in batch],
            "texts": [item.text for item in batch],
            "words": words_batch,
            "gold_triplets": [item.triplets for item in batch],
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "word_ids": word_ids,
            "word_to_token": word_to_token,
            "word_lengths": word_lengths,
            "spans": spans,
            "span_valid": span_valid,
            "pair_valid": pair_valid,
            "pair_va": pair_va,
        }


def build_dataloader(
    records: List[Dict[str, Any]],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    shuffle: bool,
    is_train: bool,
) -> DataLoader:
    dataset = VAASTEDataset(records)
    collator = Collator(model_cfg)
    return DataLoader(
        dataset,
        batch_size=train_cfg.batch_size if is_train else train_cfg.eval_batch_size,
        shuffle=shuffle,
        num_workers=train_cfg.num_workers,
        pin_memory=train_cfg.pin_memory,
        collate_fn=collator,
        persistent_workers=train_cfg.num_workers > 0,
        prefetch_factor=train_cfg.dataloader_prefetch_factor if train_cfg.num_workers > 0 else None,
    )
