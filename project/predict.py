import argparse
import json
from typing import Dict, List

import torch
from tqdm import tqdm

from .dataset import Example
from .eval import decode_triplets, write_jsonl_predictions
from .rule_based import HeuristicTripletExtractor, build_heuristic_extractor
from .utils import get_device, load_checkpoint


def load_input_records(path: str) -> List[Example]:
    records: List[Example] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records.append(
                Example(
                    sid=payload.get("ID", str(line_index)),
                    text=payload["Text"],
                    words=HeuristicTripletExtractor.tokenize_text(payload["Text"]),
                    domain=payload.get("domain", "inference"),
                    triplets=[],
                )
            )
    return records


def batch_examples(examples: List[Example], batch_size: int):
    for start in range(0, len(examples), batch_size):
        yield examples[start : start + batch_size]


@torch.no_grad()
def predict_file(
    checkpoint_path: str,
    input_path: str,
    output_path: str,
    batch_size: int = 16,
    nrc_vad_path: str = None,
    device_name: str = "cuda",
) -> None:
    from .dataset import Collator

    device = get_device(device_name)
    model, model_cfg, checkpoint = load_checkpoint(checkpoint_path, device, nrc_vad_path=nrc_vad_path)
    collator = Collator(model_cfg)
    examples = load_input_records(input_path)
    heuristic = build_heuristic_extractor(checkpoint["train_config"]["train_paths"])

    all_ids: List[str] = []
    all_words: List[List[str]] = []
    all_predictions = []

    model.eval()
    for chunk in tqdm(list(batch_examples(examples, batch_size)), desc="Predict"):
        batch = collator(chunk)
        batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
        outputs = model(batch)
        predictions = decode_triplets(outputs, batch, model_cfg)
        for index, words in enumerate(batch["words"]):
            if not predictions[index]:
                predictions[index] = heuristic.extract(words)
        all_ids.extend(batch["ids"])
        all_words.extend(batch["words"])
        all_predictions.extend(predictions)

    write_jsonl_predictions(output_path, all_ids, all_words, all_predictions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--nrc_vad_path", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict_file(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_path=args.output,
        batch_size=args.batch_size,
        nrc_vad_path=args.nrc_vad_path,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
