from typing import Callable, Optional

import torch
import math
import triton
import triton.language as tl


class AdamWOptimizer(torch.optim.Optimizer):
    def __init__(self, params, betas, weight_decay, lr=1e-3, eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, 'eps': eps, 'betas': betas, 'weight_decay': weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group['betas']
            eps = group['eps']

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                t = state.get("t", 1)
                state["t"] = t + 1
                
                if 'm' not in state:
                    state['m'] = torch.zeros_like(p)
                if 'v' not in state:
                    state['v'] = torch.zeros_like(p)

                lr_t = lr * (math.sqrt(1 - beta2 ** t)) / (1 - beta1 ** t)

                grad = p.grad

                if p.ndim in (1, 2) and p.data.is_cuda:
                    if p.ndim == 1:
                        weight = p.data.unsqueeze(0)
                        grad = grad.unsqueeze(0)
                        m = state['m'].unsqueeze(0)
                        v = state['v'].unsqueeze(0)
                    else:
                        weight = p.data
                        grad = grad
                        m = state['m']
                        v = state['v']

                    row_size = weight.shape[0]
                    col_size = weight.shape[1]
                    opt_step[lambda x: (triton.cdiv(row_size, x['BLOCK_SIZE0']), triton.cdiv(col_size, x['BLOCK_SIZE1']))](
                        weight, grad, m, v,
                        weight.stride(0), weight.stride(1),
                        grad.stride(0),  grad.stride(1),
                        m.stride(0), m.stride(1),
                        v.stride(0), v.stride(1),
                        lr, lr_t,
                        beta1,
                        beta2,
                        weight_decay,
                        alpha=1 - beta1,
                        value=1 - beta2,
                        eps=eps,
                        row_size=weight.shape[0],
                        col_size=weight.shape[1],
                    )
                else:
                    state['m'].mul_(beta1).add_(grad, alpha=1 - beta1)
                    state['v'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                    # p -= lr * weight_decay * p
                    p.mul_(1 - lr * weight_decay)
                    # p -= lr_t * state['m'] / (torch.sqrt(state['v']) + eps)
                    p.sub_(lr_t * state['m'] / (torch.sqrt(state['v']) + eps))

                p.grad = None

        return loss


@triton.autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_SIZE0': 32, 'BLOCK_SIZE1': 32}),
        triton.Config(kwargs={'BLOCK_SIZE0': 32, 'BLOCK_SIZE1': 64}),
        triton.Config(kwargs={'BLOCK_SIZE0': 64, 'BLOCK_SIZE1': 64}),
    ],
    key=['row_size', 'col_size'],
    restore_value=['w_ptr', 'm_ptr', 'v_ptr']
)
@triton.jit
def opt_step(
    w_ptr, grad_ptr, m_ptr, v_ptr,
    w_stride0, w_stride1,
    grad_stride0, grad_stride1,
    m_stride0, m_stride1,
    v_stride0, v_stride1,
    lr: tl.float32, 
    lr_t: tl.float32,
    beta1: tl.float32,
    beta2: tl.float32,
    weight_decay: tl.float32,
    alpha: tl.float32,
    value: tl.float32,
    eps: tl.float32,
    row_size: tl.constexpr, 
    col_size: tl.constexpr,
    BLOCK_SIZE0: tl.constexpr,
    BLOCK_SIZE1: tl.constexpr
):
    index1 = tl.program_id(0)
    index2 = tl.program_id(1)

    w_block_ptr = tl.make_block_ptr(
        w_ptr,
        shape=(row_size, col_size),
        strides=(w_stride0, w_stride1),
        offsets=(index1 * BLOCK_SIZE0, index2 * BLOCK_SIZE1),
        block_shape=(BLOCK_SIZE0, BLOCK_SIZE1),
        order=(1, 0),
    )
    w_block = tl.load(w_block_ptr, boundary_check=(0, 1), padding_option="zero")
    grad_block_ptr = tl.make_block_ptr(
        grad_ptr,
        shape=(row_size, col_size),
        strides=(grad_stride0, grad_stride1),
        offsets=(index1 * BLOCK_SIZE0, index2 * BLOCK_SIZE1),
        block_shape=(BLOCK_SIZE0, BLOCK_SIZE1),
        order=(1, 0),
    )
    grad_block = tl.load(grad_block_ptr, boundary_check=(0, 1), padding_option="zero")
    m_block_ptr = tl.make_block_ptr(
        m_ptr,
        shape=(row_size, col_size),
        strides=(m_stride0, m_stride1),
        offsets=(index1 * BLOCK_SIZE0, index2 * BLOCK_SIZE1),
        block_shape=(BLOCK_SIZE0, BLOCK_SIZE1),
        order=(1, 0),
    )
    m_block = tl.load(m_block_ptr, boundary_check=(0, 1), padding_option="zero")
    v_block_ptr = tl.make_block_ptr(
        v_ptr,
        shape=(row_size, col_size),
        strides=(v_stride0, v_stride1),
        offsets=(index1 * BLOCK_SIZE0, index2 * BLOCK_SIZE1),
        block_shape=(BLOCK_SIZE0, BLOCK_SIZE1),
        order=(1, 0),
    )
    v_block = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # state['m'].mul_(beta1).add_(grad, alpha=1 - beta1)
    m_block = m_block * beta1 + grad_block * alpha
    # state['v'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    v_block = v_block * beta2 + grad_block * grad_block * value
    # p.data -= lr * weight_decay * p.data
    w_block = w_block - lr * weight_decay * w_block
    # p.data -= lr_t * state['m'] / (torch.sqrt(state['v']) + eps)
    w_block = w_block - lr_t * m_block / (tl.sqrt(v_block) + eps)

    tl.store(m_block_ptr, m_block.to(m_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(v_block_ptr, v_block.to(v_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(w_block_ptr, w_block.to(w_ptr.dtype.element_ty), boundary_check=(0, 1))
