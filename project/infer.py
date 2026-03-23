import argparse
import json
from typing import Dict, List

import torch

from .config import ModelConfig
from .dataset import Example
from .eval import decode_triplets
from .rule_based import HeuristicTripletExtractor, build_heuristic_extractor
from .utils import get_device, load_checkpoint, va_to_str


def build_single_batch(text: str, sample_id: str, model_cfg: ModelConfig) -> Dict:
    from .dataset import Collator

    example = Example(
        sid=sample_id,
        text=text,
        words=HeuristicTripletExtractor.tokenize_text(text),
        domain="inference",
        triplets=[],
    )
    return Collator(model_cfg)([example])


@torch.no_grad()
def infer_text(
    checkpoint_path: str,
    text: str,
    sample_id: str = "infer-1",
    nrc_vad_path: str = None,
    device_name: str = "cuda",
) -> Dict[str, List[Dict[str, str]]]:
    device = get_device(device_name)
    model, model_cfg, checkpoint = load_checkpoint(checkpoint_path, device, nrc_vad_path=nrc_vad_path)
    heuristic = build_heuristic_extractor(checkpoint["train_config"]["train_paths"])
    batch = build_single_batch(text, sample_id, model_cfg)
    batch["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
    batch["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)

    outputs = model(batch)
    predictions = decode_triplets(outputs, batch, model_cfg)[0]
    if not predictions:
        predictions = heuristic.extract(batch["words"][0])

    triplets = []
    words = batch["words"][0]
    for aspect_span, opinion_span, valence, arousal in predictions:
        triplets.append(
            {
                "Aspect": " ".join(words[aspect_span[0] : aspect_span[1]]),
                "Opinion": " ".join(words[opinion_span[0] : opinion_span[1]]),
                "VA": va_to_str(valence, arousal),
            }
        )
    return {"ID": sample_id, "Triplet": triplets}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--id", default="infer-1")
    parser.add_argument("--nrc_vad_path", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = infer_text(
        checkpoint_path=args.checkpoint,
        text=args.text,
        sample_id=args.id,
        nrc_vad_path=args.nrc_vad_path,
        device_name=args.device,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
