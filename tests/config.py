
from dataclasses import dataclass, field
from typing import Tuple



@dataclass
class TransformerConfig:
    d_model: int = 512
    d_ff: int = 1024
    num_heads: int = 16

    num_layers: int = 8

    max_seq_len: int = 1024
    rope_theta: float = 1e4
    vocab_size: int = None


@dataclass
class OptimizerConfig:
    betas: Tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    lr: float = 1e-3
    eps: float =1e-8


@dataclass
class PipelineConfig:
    max_l2_norm: float = 1.0
    batch_size: int = 128
    context_length: int = 256

    ac_budget: float = 0.2

    loss_log_freq: int = 10
    checkpoint_freq: int = 100

    use_sdpa_kernel: bool = True


@dataclass
class TrainingConfig:
    model_config: TransformerConfig
    optimizer_config: OptimizerConfig = field(default_factory=OptimizerConfig)
    pipeline_config: PipelineConfig = field(default_factory=PipelineConfig)
    

_global_config = None

def get_config():
    global _global_config
    return _global_config

def set_config(config):
    global _global_config

    _global_config = config