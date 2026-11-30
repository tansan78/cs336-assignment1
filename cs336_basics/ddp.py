import torch
import torch.distributed as dist


class DDPModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, **kwargs):
        super().__init__(**kwargs)

        self.module = model

        type_p = {}
        for p in self.module.parameters():
            if p.data.dtype not in type_p:
                type_p[p.data.dtype] = []
            type_p[p.data.dtype].append(p)


        for type, p_list in type_p.items():
            tensor_list = [p.data for p in p_list]

            packed_tensor = torch._utils._flatten_dense_tensors(tensor_list)
            dist.broadcast(packed_tensor, src=0, async_op=False)
            if dist.get_rank() == 0:
                continue

            unpacked_tensor = torch._utils._unflatten_dense_tensors(packed_tensor, tensor_list)
            for i in range(len(p_list)):
                p_list[i].data = unpacked_tensor[i]

        # register post grad handler
        self.grad_sync_handles = []
        for p in self.module.parameters():
            if not p.requires_grad:
                continue
            p.register_post_accumulate_grad_hook(self.on_post_grad)

    def on_post_grad(self, p):
        self.grad_sync_handles.append(
            dist.all_reduce(p.grad.data, op=dist.ReduceOp.AVG, async_op=True))

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self):
        for handle in self.grad_sync_handles:
           handle.wait()
        self.grad_sync_handles.clear()
            