
from dataclasses import dataclass, field
from typing import Tuple



@dataclass
class TransformerConfig:
    d_model: int = 2048
    d_ff: int = 11008
    num_heads: int = 32

    num_layers: int = 16

    max_seq_len: int = 32768
    rope_theta: float = 1e4
    vocab_size: int = None

    eps: float = 1e-5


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

    ac_budget: float = 0.8

    loss_log_freq: int = 10
    checkpoint_freq: int = 10_000

    use_sdpa_kernel: bool = True
    compile_model: bool = True

    use_fsdp: bool = True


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


_global_context = {
    'pg': {
        'pg_reduce_comm': None,
    },
    'stream': {
        'compute_stream': None,
        'reduce_stream': None
    }
}

def set_pg_streams(pg_reduce_comm, compute_stream, reduce_stream):
    global _global_context

    if pg_reduce_comm is not None:
        _global_context['pg']['pg_reduce_comm'] = pg_reduce_comm
    if compute_stream is not None:
        _global_context['pg']['compute_stream'] = compute_stream
    if reduce_stream is not None:
        _global_context['pg']['reduce_stream'] = reduce_stream


def get_pg_reduce_comm():
    return _global_context['pg']['pg_reduce_comm']

def get_compute_stream():
    return _global_context['pg']['compute_stream']

def get_reduce_stream():
    return _global_context['pg']['reduce_stream']
