from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VAConfig:
    encoder_name: str = "bert-base-uncased"
    max_seq_len: int = 128
    max_span_len: int = 5
    pair_hidden_size: int = 512
    pair_transformer_layers: int = 2
    pair_transformer_heads: int = 8
    pair_dropout: float = 0.1
    tau: float = 0.15
    max_pairs_per_sample: int = 256
    span_prune_topk: Optional[int] = 200
    va_fusion_alpha: float = 0.6
    selection_threshold: float = 0.5


@dataclass
class VATrainConfig:
    train_paths: List[str] = field(default_factory=lambda: [
        "data/lap/train_triplets.txt",
        "data/res16/train_triplets.txt",
    ])
    dev_paths: List[str] = field(default_factory=lambda: [
        "data/lap/dev_triplets.txt",
        "data/res16/dev_triplets.txt",
    ])
    test_paths: List[str] = field(default_factory=lambda: [
        "data/lap/test_triplets.txt",
        "data/res16/test_triplets.txt",
    ])
    output_dir: str = "outputs_va"
    nrc_vad_path: Optional[str] = None

    batch_size: int = 8
    eval_batch_size: int = 8
    num_workers: int = 8
    pin_memory: bool = True

    epochs: int = 8
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip_norm: float = 1.0

    use_amp: bool = True
    use_data_parallel: bool = True
    device: str = "cuda"
    seed: int = 42
    early_stop_patience: int = 4

    mse_weight: float = 1.0
    focal_weight: float = 0.3
    dice_weight: float = 0.2
    contrastive_weight: float = 0.2

    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    contrastive_margin: float = 0.5

    tau_search_min: float = 0.05
    tau_search_max: float = 0.45
    tau_search_steps: int = 9
