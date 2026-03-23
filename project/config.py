from dataclasses import dataclass, field
from typing import List, Optional


SUPPORTED_ENCODERS = (
    "microsoft/deberta-v3-base",
    "bert-base-uncased",
    "roberta-base",
)


@dataclass
class ModelConfig:
    encoder_name: str = "microsoft/deberta-v3-base"
    max_seq_len: int = 160
    max_span_len: int = 5
    pair_score_hidden: int = 512
    feature_dropout: float = 0.1
    top_k_pairs: int = 128
    pair_transformer_layers: int = 2
    pair_transformer_heads: int = 8
    pair_transformer_ffn: int = 1024
    va_head_hidden: int = 256
    fusion_mode: str = "weighted_sum"  # weighted_sum | mlp
    fusion_alpha: float = 0.6
    selection_threshold: float = 0.5
    va_min: float = 1.0
    va_max: float = 9.0
    use_gradient_checkpointing: bool = True
    output_hidden_states: bool = False
    local_files_only: bool = False


@dataclass
class TrainConfig:
    train_paths: List[str] = field(default_factory=list)
    dev_paths: List[str] = field(default_factory=list)
    test_paths: List[str] = field(default_factory=list)
    output_dir: str = "outputs_va_aste"
    nrc_vad_path: Optional[str] = None

    batch_size: int = 8
    eval_batch_size: int = 8
    epochs: int = 10
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip_norm: float = 1.0

    num_workers: int = 0
    pin_memory: bool = True

    use_amp: bool = True
    device: str = "cuda"
    seed: int = 42
    early_stop_patience: int = 4

    lambda_pair: float = 0.2
    use_pair_bce_loss: bool = True
    use_contrastive_loss: bool = True
    contrastive_margin: float = 1.0
    va_tolerance: float = 0.5

    save_predictions: bool = True
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    dataloader_prefetch_factor: int = 2
    cpu_num_threads: int = 8


# Backwards-compatible aliases for older repo code.
VAConfig = ModelConfig
VATrainConfig = TrainConfig
