
from collections.abc import Iterable

from cs336_basics.config import TransformerConfig, TrainingConfig, set_config, get_pg_reduce_comm, set_pg_streams
from cs336_basics.fsdp import FSDPModule
from cs336_basics.model import TransformerLM, ROPE
from cs336_basics.optimizer import AdamWOptimizer
from tests.test_tokenizer import get_tokenizer_from_vocab_merges_path, VOCAB_PATH, MERGES_PATH
from tests.adapters import run_get_batch, run_cross_entropy, run_gradient_clipping, run_save_checkpoint

import torch
import torch .distributed as dist
import numpy as np
import time
from pathlib import Path
import logging
import json
import dataclasses
import os


class TrainPipeline:
    def __init__(self, 
                 config: TrainingConfig, 
                 model: TransformerLM, 
                 optimizer: AdamWOptimizer,
                 run_dir: str, 
                 run_id: int,
                 device='cpu',
                 tb_dir=None):
        self.config = config
        assert self.config.model_config.vocab_size is not None
        self.model = model
        self.optimizer = optimizer

        self.run_dir = run_dir
        self.device = device
        self.run_id = run_id

        self.tb_dir = tb_dir

        self.scaler = torch.amp.GradScaler(self.device,enabled=True if device == 'cuda' else False)

        self.loss_fn = run_cross_entropy
        if config.pipeline_config.compile_model:
            self.loss_fn = torch.compile(self.loss_fn)

    @classmethod
    def create(cls, test=False, device='cpu', output_base_dir=None):
        tokenizer = get_tokenizer_from_vocab_merges_path(
            vocab_path=VOCAB_PATH,
            merges_path=MERGES_PATH,
            special_tokens=["<|endoftext|>"]
        )

        run_id = int(time.time())
        run_dir = f"{output_base_dir}/run_{run_id}/{torch.distributed.get_rank()}"

        Path(run_dir).mkdir(parents=True, exist_ok=True)
        config_path = f"{run_dir}/config.json"
        config = TrainingConfig(model_config=TransformerConfig(vocab_size=tokenizer.get_voc_size()))
        if not Path(config_path).is_file():
            with open(config_path, "w") as f:
                json.dump(dataclasses.asdict(config), f, indent=2)
        
        set_config(config)

        if test:
            config.model_config.num_layers = 2
            config.pipeline_config.loss_log_freq = 1
        print(f"config: {config}")

        rope = ROPE(d_k=config.model_config.d_model // config.model_config.num_heads, 
                    theta=config.model_config.rope_theta,
                    max_seq_len=config.model_config.max_seq_len,
                    device=device)
        model = TransformerLM(config.model_config, rope).to(device)
        model.init_params()

        # use FSDP if needed
        if config.pipeline_config.use_fsdp:
            model = FSDPModule(model)
            shard_mods = [layer for layer in model.module.layers]
            model.shard(shard_mods)

        if config.pipeline_config.compile_model and not config.pipeline_config.use_fsdp:
            model = torch.compile(model)

        optimizer = AdamWOptimizer(model.parameters(),
                                   config.optimizer_config.betas, 
                                   config.optimizer_config.weight_decay,
                                   lr=config.optimizer_config.lr,
                                   eps=config.optimizer_config.eps)
    
        return cls(config, model, optimizer, run_dir, run_id, device, tb_dir=run_dir)
        
    def before_training(self):
        ## TODO; load weights

        assert (self.config.pipeline_config.ac_budget >= 0 and
                self.config.pipeline_config.ac_budget <= 1.0), f"invalid ac budget: {self.config.pipeline_config.ac_budget}"
        torch._functorch.config.activation_memory_budget = self.config.pipeline_config.ac_budget

    def train(self, input_tokenized_file, steps=1_000):
        dataset = np.memmap(input_tokenized_file, dtype=np.uint16, mode='r')

        history = []
        last_saved_pos = 0

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=100, warmup=3, active=5, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(self.tb_dir),
            record_shapes=True,
            profile_memory=False,
            with_stack=True,
        ) as prof:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            examples = 0
            start_event.record()
            for step in range(steps):
                if step == 0:
                    torch.cuda.memory._record_memory_history()
                elif step == 3:
                    torch.cuda.memory._dump_snapshot(f"{self.tb_dir}/my_snapshot.pickle")
                    torch.cuda.memory._record_memory_history(enabled=False)

                with torch.profiler.record_function(f"## get_batch step {step} ##"):
                    batch, labels = run_get_batch(
                        dataset, 
                        self.config.pipeline_config.batch_size, 
                        self.config.pipeline_config.context_length, 
                        self.device
                    )

                try:
                    loss = self.train_step(step, batch, labels)
                except torch.OutOfMemoryError as e:
                    if step < 3:
                        torch.cuda.memory._dump_snapshot(f"{self.tb_dir}/oom_snapshot.pickle")
                    raise e

                prof.step()

                # Stats
                examples += batch.shape[0]
                if step % self.config.pipeline_config.loss_log_freq == 0:
                    end_event.record()
                    end_event.synchronize()
                    latency_ms = start_event.elapsed_time(end_event)
                    qps = 1000 * examples / latency_ms

                    start_event.record()
                    examples = 0

                    loss_val = loss.item()
                    logging.info(f'{step=}: loss={loss_val}, qps={qps}')
                    history.append({'step': step, 'loss': loss_val, 'qps': qps})
                
                if step > 0 and (step % self.config.pipeline_config.checkpoint_freq == 0):
                    ck_file = self.checkpoint(step)

                    history.append({'step': step, 'ck_file': ck_file, 'loss': loss.item()})
                    with open(f"{self.run_dir}/loss.text", "a") as f:
                        while last_saved_pos < len(history):
                            print(json.dumps(history[last_saved_pos]), file=f)
                            last_saved_pos += 1

    def train_step(self, step, in_indices, labels):
        amp_dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        with torch.profiler.record_function(f"## forward step {step} ##"), \
            torch.autocast(device_type=self.device, dtype=amp_dtype):
            lm_output = self.model(in_indices)
        
        # zero'ed in optimizer
        # self.model.zero_grad()

        with torch.profiler.record_function(f"## loss step {step} ##"), \
            torch.autocast(device_type=self.device, dtype=amp_dtype):
            voc_size = lm_output.shape[-1]
            loss = self.loss_fn(lm_output.reshape(-1, voc_size), labels.reshape(-1))
        # print(loss.shape)

        with torch.profiler.record_function(f"## backward step {step} ##"):
            self.scaler.scale(loss).backward()
            # loss.backward()

            if self.config.pipeline_config.use_fsdp:
                self.model.finish_gradient_synchronization()

            self.scaler.unscale_(self.optimizer)

            if self.config.pipeline_config.use_fsdp:
                l2_norm = self.model.compute_grad_l2_norm()
                run_gradient_clipping_with_l2_norm(
                    self.model.parameters(), 
                    l2_norm,
                    max_l2_norm=self.config.pipeline_config.max_l2_norm)
            else:
                run_gradient_clipping(self.model.parameters(),
                                      max_l2_norm=self.config.pipeline_config.max_l2_norm)

        with torch.profiler.record_function(f"## optimizer step {step} ##"):
            # self.optimizer.step()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        return loss
    
    def checkpoint(self, step):
        path_dir = f"{self.run_dir}/checkpoints"
        output_dir = Path(path_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        ts = int(time.time())
        file_path = f"{path_dir}/{ts}.pt"
        run_save_checkpoint(self.model, self.optimizer, step, file_path)

        return file_path


def run_gradient_clipping_with_l2_norm(parameters: Iterable[torch.nn.Parameter], l2_norm, max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    eps = 1e-6
    if l2_norm < max_l2_norm:
        return

    grads = [p.grad for p in parameters if p.grad is not None]
    c = max_l2_norm / (l2_norm + eps)
    with torch.no_grad():
         torch._foreach_mul_(grads, c)


def setup_pg(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)

    all_ranks = list(range(world_size))
    pg_prefetch_comm = dist.new_group(ranks=all_ranks, backend="nccl")
    compute_stream = torch.cuda.current_stream('cuda')
    prefetch_stream = torch.cuda.Stream(device='cuda')

    set_pg_streams(pg_prefetch_comm, compute_stream, prefetch_stream)


def start_process(rank, world_size):
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"Device Count: {torch.cuda.device_count()}")
    
    setup_pg(rank, world_size)
    pipeline = TrainPipeline.create(test=False, 
                                    device='cuda',
                                    output_base_dir='/root/data_output/output')
    pipeline.before_training()
    pipeline.train(input_tokenized_file='/root/data/TinyStoriesV2-GPT4-valid.bin',
                steps=200)
    destroy_pg()


def destroy_pg():
    if get_pg_reduce_comm() is not None:
        dist.destroy_process_group(get_pg_reduce_comm())

    dist.destroy_process_group()


if __name__ == "__main__":
    pipeline = TrainPipeline.create(data_base_dir='./data',
                                    run_id=1, 
                                    test=True,
                                    device='mps')
    pipeline.before_training()
    pipeline.train(input_tokenized_file='./data/TinyStoriesV2-GPT4-valid.bin', steps=3)
