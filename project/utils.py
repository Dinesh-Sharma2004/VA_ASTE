import json
import os
import random
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch

from .config import ModelConfig, TrainConfig
from .dataset import NRCVADLexicon
from .model import VAASTEModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str) -> torch.device:
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(payload: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_config(path: str) -> Tuple[ModelConfig, TrainConfig]:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith((".yaml", ".yml")):
            import yaml

            payload = yaml.safe_load(handle)
        else:
            payload = json.load(handle)
    return ModelConfig(**payload.get("model", {})), TrainConfig(**payload.get("train", payload.get("training", {})))


def serializable_config(config: Any) -> Dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    return dict(config)


def va_to_str(valence: float, arousal: float) -> str:
    return f"{valence:.2f}#{arousal:.2f}"


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    nrc_vad_path: str = None,
) -> Tuple[VAASTEModel, ModelConfig, Dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = ModelConfig(**checkpoint["model_config"])
    if model_config.local_files_only is False:
        model_config.local_files_only = True
    lexicon = NRCVADLexicon(nrc_vad_path or checkpoint.get("nrc_vad_path"))
    model = VAASTEModel(model_config, lexicon).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, model_config, checkpoint
