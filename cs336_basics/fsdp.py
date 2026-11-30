from typing import List

import torch
import torch.distributed as dist
from functools import partial

from cs336_basics.config import *


class FSDPModule(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, **kwargs):
        super().__init__(**kwargs)

        self.module = model
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.prefetch_step = 1
        
        # sync up all parameters; this is not necessary to sync up all parameters; but let us keep it simple
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0, async_op=False)
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(partial(self.on_post_accumulate_grad))


    def shard(self, ordered_mods: List[torch.nn.Module]):
        # all mods must not embed with each other
        self.ordered_mods = ordered_mods
        self.prefetch_handles = [None] * len(ordered_mods)
        self.reduce_handles = []

        # track all local weights in fp32; 
        # note this does not handle embedded modules well;
        registered_mods = set()
        for mod in self.ordered_mods:
            if mod in registered_mods:
                continue
            registered_mods.add(mod)

            mod.register_forward_pre_hook(self.on_forward_pre_hook)
            mod.register_forward_hook(self.on_forward_hook)
            mod.register_full_backward_pre_hook(self.on_backward_pre_hook)

            for p in mod.parameters(recurse=True):
                if p.data.ndim > 1:
                    # do not shard 1 dimension parameter
                    torch._assert(p.data.shape[0] > self.world_size and (p.data.shape[0] % self.world_size == 0),
                                  f"parameter dimension ({p.data.shape[0]}) is not multiple of world size ({self.world_size})")
    
                    local_size = p.data.shape[0] // self.world_size
                    p.full_weight = p.data
                    p.partial_weight = p.data[self.rank * local_size : (self.rank * local_size + local_size)].detach().clone().to(torch.float32)
                    # release storage
                    p.full_weight.untyped_storage().resize_(0)
                    p.data = p.partial_weight

        self.cur_mod_index = 0
        

    def on_forward_pre_hook(self, mod, inputs):
        if self.prefetch_handles[self.cur_mod_index] is None:
            # synchronously gather parameters
            for p in mod.parameters(recurse=True):
                if p.data.ndim == 1:
                    continue

                # replace with full weight
                p.full_weight.untyped_storage().resize_(p.full_weight.numel() * p.full_weight.element_size())
                dist.all_gather_into_tensor(p.full_weight, p.partial_weight.to(p.full_weight.dtype), async_op=False)
                p.data = p.full_weight
        else:
            for handle, p in self.prefetch_handles[self.cur_mod_index]:
                handle.wait()
                p.data = p.full_weight

        # prefetch next a few layers if needed
        for index in range(self.cur_mod_index + 1, 
                            min(self.cur_mod_index + 1 + self.prefetch_step, len(self.prefetch_handles))):
            if self.prefetch_handles[index] is not None:
                continue

            self.prefetch_handles[index] = []
            prefetch_mod = self.ordered_mods[index]
            for p in prefetch_mod.parameters(recurse=True):
                if p.data.ndim == 1:
                    continue

                # replace with full weight
                p.full_weight.untyped_storage().resize_(p.full_weight.numel() * p.full_weight.element_size())
                handle = dist.all_gather_into_tensor(
                    p.full_weight,
                    p.partial_weight.to(p.full_weight.dtype),
                    # group=get_pg_prefetch_comm(),
                    async_op=True
                )
                self.prefetch_handles[index].append((handle, p))

    def on_forward_hook(self, mod, inputs, outputs):
        # swap back local weights
        for p in mod.parameters(recurse=True):
            if hasattr(p, 'partial_weight'):
                p.data = p.partial_weight
                p.full_weight.untyped_storage().resize_(0)

        self.prefetch_handles[self.cur_mod_index] = None
        self.cur_mod_index += 1

    def on_backward_pre_hook(self, mod, grad_output):
        if self.prefetch_handles[self.cur_mod_index] is None:
            # synchronously gather parameters
            for p in mod.parameters(recurse=True):
                if p.data.ndim == 1:
                    continue

                # replace with full weight
                p.full_weight.untyped_storage().resize_(p.full_weight.numel() * p.full_weight.element_size())
                dist.all_gather_into_tensor(p.full_weight, p.partial_weight.to(p.full_weight.dtype), async_op=False)
                p.data = p.full_weight
        else:
            for handle, p in self.prefetch_handles[self.cur_mod_index]:
                handle.wait()
                p.data = p.full_weight
            self.prefetch_handles[self.cur_mod_index] = None

         # prefetch next 2 layers if needed
        for index in range(max(0, self.cur_mod_index - self.prefetch_step), self.cur_mod_index):
            if self.prefetch_handles[index] is not None:
                continue

            self.prefetch_handles[index] = []
            prefetch_mod = self.ordered_mods[index]
            for p in prefetch_mod.parameters(recurse=True):
                if p.data.ndim == 1:
                    continue

                # replace with full weight
                p.full_weight.untyped_storage().resize_(p.full_weight.numel() * p.full_weight.element_size())
                handle = dist.all_gather_into_tensor(
                    p.full_weight,
                    p.partial_weight.to(p.full_weight.dtype), 
                    # group=get_pg_prefetch_comm(),
                    async_op=True
                )
                self.prefetch_handles[index].append((handle, p))

        self.cur_mod_index -= 1

    def on_backward_hook(self, mod, grad_output, grad_input):
        # TODO: free up full weights of parameters which don't need grad
        pass

    def on_post_accumulate_grad(self, param):
        if param.data.ndim == 1 or (not hasattr(param, 'partial_weight')):
            handle = dist.all_reduce(
                param.grad.data, 
                op=dist.ReduceOp.AVG, 
                group=get_pg_reduce_comm(),
                async_op=True
            )
            self.reduce_handles.append((handle, None, None))
        else:
            output = torch.empty(
                param.partial_weight.shape, 
                dtype=param.dtype, 
                device=param.partial_weight.device)
            handle = dist.reduce_scatter_tensor(
                output, 
                param.grad.to(output.dtype), 
                group=get_pg_reduce_comm(),
                op=dist.ReduceOp.AVG, 
                async_op=True)
            self.reduce_handles.append((handle, param, output))

            param.full_weight.untyped_storage().resize_(0)
            
    def forward(self, *args, **kwargs):
        for i in range(len(self.ordered_mods)):
            self.prefetch_handles[i] = None
        self.cur_mod_index = 0

        result = self.module(*args, **kwargs)

        for i in range(len(self.ordered_mods)):
            self.prefetch_handles[i] = None
        self.cur_mod_index = len(self.ordered_mods) - 1

        return result

    def finish_gradient_synchronization(self):
        for handle, p, accumul_grad in self.reduce_handles:
            handle.wait()
            if p is not None and hasattr(p, 'partial_weight'):
                p.data = p.partial_weight
                p.grad.data = accumul_grad
        self.reduce_handles = []

    def compute_grad_l2_norm(self):
        partial_grads = [p.grad for p in self.module.parameters(recurse=True)
                         if hasattr(p, 'partial_weight')]
        squared_partial_grads = torch._foreach_pow(partial_grads, 2.0)
        squared_sum_partial_grads = torch.stack([torch.sum(sq) for sq in squared_partial_grads]).sum()

        dist.all_reduce(
            squared_sum_partial_grads, 
            op=dist.ReduceOp.SUM, 
            async_op=False)

        unsharded_grads = [p.grad for p in self.module.parameters(recurse=True)
                           if not hasattr(p, 'partial_weight')]
        squared_unsharded_grads = torch._foreach_pow(unsharded_grads, 2.0)
        squared_sum_unsharded_grads = torch.stack([torch.sum(sq) for sq in squared_unsharded_grads]).sum()

        return torch.sqrt(squared_sum_partial_grads + squared_sum_unsharded_grads)