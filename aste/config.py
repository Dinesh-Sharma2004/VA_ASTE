from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ASTEConfig:
    encoder_name: str = "bhadresh-savani/distilbert-base-uncased-emotion"
    max_seq_len: int = 128
    max_span_len: int = 5
    hidden_size: int = 768
    pair_hidden_size: int = 512
    pair_transformer_layers: int = 2
    pair_transformer_heads: int = 8
    pair_dropout: float = 0.1
    tau: float = 0.2
    max_pairs_per_sample: int = 256
    span_prune_topk: Optional[int] = 200


@dataclass
class TrainingConfig:
    train_path: str = "data/train_triplets.txt"
    val_path: str = "data/dev_triplets.txt"
    test_path: str = "data/test_triplets.txt"
    cross_domain_test_path: Optional[str] = None
    dev_split_ratio: float = 0.1
    output_dir: str = "outputs"
    batch_size: int = 8
    eval_batch_size: int = 8
    epochs: int = 20
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip_norm: float = 1.0
    num_workers: int = 8
    pin_memory: bool = True
    use_amp: bool = True
    use_data_parallel: bool = True
    early_stop_patience: int = 5

    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    dice_smooth: float = 1.0
    contrastive_margin: float = 0.5

    ce_weight: float = 1.0
    focal_weight: float = 0.4
    dice_weight: float = 0.2
    contrastive_weight: float = 0.2

    seed: int = 42
    device: str = "cuda"

    tau_search_min: float = 0.05
    tau_search_max: float = 0.65
    tau_search_steps: int = 13


@dataclass
class RuntimeState:
    best_val_f1: float = 0.0
    best_epoch: int = -1
    global_step: int = 0
    history: dict = field(default_factory=lambda: {
        "train_loss": [],
        "val_loss": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "tau": [],
    })
