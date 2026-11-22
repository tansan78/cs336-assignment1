
import torch
import triton
import triton.language as tl
import math

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_ob, stride_oh, stride_oq, stride_od,
    stride_lb, stride_lh, stride_lq,
    N_QUERIES, N_KEYS,
    scale: tl.float32,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causual: tl.constexpr
    ):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    head_index = tl.program_id(2)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    # load Q block
    Q_block = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    # O and L are initialized to be 0
    o = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE, ), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), value=float("-inf"), dtype=tl.float32)

    for j in tl.range(0, (N_KEYS + K_TILE_SIZE - 1) // K_TILE_SIZE):
        
        K_block = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_block = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        S = tl.dot(Q_block, K_block.T) * tl.cast(scale, tl.float32)
        
        row_index = tl.trans(
            tl.trans(tl.full(S.shape, value=query_tile_index * Q_TILE_SIZE, dtype=tl.int32)) + \
            tl.arange(0, S.shape[0])[None, :])
        col_index = tl.full(S.shape, value=j * K_TILE_SIZE, dtype=tl.int32) + \
            tl.arange(0, S.shape[1])[None, :]
        S = tl.where(
            (row_index < N_QUERIES) & (col_index < N_KEYS) & (row_index >= col_index if is_causual else True),
            S,
            tl.cast(float("-inf"), tl.float32)
        )
        
        m_j = tl.maximum(m, tl.max(S, axis=1))

        P = tl.exp(S - m_j[:, None])
        l = tl.exp(m - m_j) * l + tl.sum(P, axis=1)
        o = tl.exp(m - m_j)[:, None] * o + tl.dot(P.to(V_block.dtype), V_block)

        m = m_j

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    

    o = o / l[:, None]
    l = m + tl.log(l)

    output_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob + head_index * stride_oh,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    tl.store(output_block_ptr, o.to(Q_block.dtype), boundary_check=(0, 1))

    l_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(query_tile_index * Q_TILE_SIZE, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0, )
    )
    tl.store(l_block_ptr, l, boundary_check=(0,))


class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causual=False):
        torch._assert(Q.ndim == 4 and K.ndim == 4 and V.ndim == 4, 
                      f"expected 4D QKV, {Q.ndim}, {K.ndim}, {V.ndim}")
        torch._assert(Q.dtype == torch.bfloat16 and K.dtype == torch.bfloat16 and V.dtype == torch.bfloat16, 
                      f"expected bf16 QKV, {Q.dtype}, {K.dtype}, {V.dtype}")
        
        Q_TILE_SIZE = 32
        K_TILE_SIZE = 64

        batch_size = Q.shape[0]
        num_heads = Q.shape[1]
        dq = Q.shape[2]
        dd = Q.shape[3]
        N_QUERIES = Q.shape[-2]
        N_KEYS = K.shape[-2]

        scale = 1 / math.sqrt(dd)
        O = torch.empty(Q.shape, device=Q.device, dtype=Q.dtype)
        L = torch.empty(Q.shape[:-1], device=Q.device)

        flash_fwd_kernel[(triton.cdiv(dq, Q_TILE_SIZE), batch_size, num_heads)](
            Q, K, V, O, L,
            Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
            K.stride(0), K.stride(1), K.stride(2), K.stride(3),
            V.stride(0), V.stride(1), V.stride(2), V.stride(3),
            O.stride(0), O.stride(1), O.stride(2), O.stride(3),
            L.stride(0), L.stride(1), L.stride(2),
            N_QUERIES, N_KEYS,
            scale, dd, Q_TILE_SIZE, K_TILE_SIZE, is_causual
        )

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causual = is_causual
        ctx.Q_TILE_SIZE = Q_TILE_SIZE
        ctx.K_TILE_SIZE = K_TILE_SIZE
        ctx.scale = scale

        return O

    @staticmethod
    def backward(ctx, grad_out):
        dO = grad_out
        Q, K, V, O, L = ctx.saved_tensors

        # return python_tiled_backward(Q, K, V, O, dO, L, ctx.scale, is_causual=ctx.is_causual) + (None,)
    
        batch_size = Q.shape[0]
        num_heads = Q.shape[1]
        dd = Q.shape[-1]
        N_QUERIES = Q.shape[-2]
        N_KEYS = K.shape[-2]
        D = (O * dO).sum(dim=-1)

        dQ = torch.empty(Q.shape, device=Q.device, dtype=Q.dtype)
        dK = torch.empty(K.shape, device=K.device, dtype=K.dtype)
        dV = torch.empty(V.shape, device=V.device, dtype=V.dtype)

        flash_bwd_kernel_dkdv[(triton.cdiv(K.shape[-2], ctx.K_TILE_SIZE), batch_size, num_heads)](
            Q, K, V,
            dO, L, D,
            dK, dV,
            Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
            K.stride(0), K.stride(1), K.stride(2), K.stride(3),
            V.stride(0), V.stride(1), V.stride(2), V.stride(3),

            dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
            L.stride(0), L.stride(1), L.stride(2),
            D.stride(0), D.stride(1), D.stride(2),

            dK.stride(0), dK.stride(1), dK.stride(2), dK.stride(3),
            dV.stride(0), dV.stride(1), dV.stride(2), dV.stride(3),

            N_QUERIES, N_KEYS, ctx.scale, dd, ctx.Q_TILE_SIZE, ctx.K_TILE_SIZE, ctx.is_causual
        )

        flash_bwd_kernel_dq[(triton.cdiv(Q.shape[-2], ctx.Q_TILE_SIZE), batch_size, num_heads)](
            Q, K, V,
            dO, L, D,
            dQ,
            Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
            K.stride(0), K.stride(1), K.stride(2), K.stride(3),
            V.stride(0), V.stride(1), V.stride(2), V.stride(3),

            dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
            L.stride(0), L.stride(1), L.stride(2),
            D.stride(0), D.stride(1), D.stride(2),

            dQ.stride(0), dQ.stride(1), dQ.stride(2), dQ.stride(3),

            N_QUERIES, N_KEYS, ctx.scale, dd, ctx.Q_TILE_SIZE, ctx.K_TILE_SIZE, ctx.is_causual
        )

        return dQ, dK, dV, None


@triton.jit
def flash_bwd_kernel_dkdv(
    Q_ptr, K_ptr, V_ptr,
    dO_ptr, L_ptr, D_ptr,
    dK_ptr, dV_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_lb, stride_lh, stride_lq,
    stride_db, stride_dh, stride_dq,
    stride_dkb, stride_dkh, stride_dkk, stride_dkd,
    stride_dvb, stride_dvh, stride_dvk, stride_dvd,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causual: tl.constexpr
):
    k_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    head_index = tl.program_id(2)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(k_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(k_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob + head_index * stride_doh,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(0, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0, )
    )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db + head_index * stride_dh,
        shape=(N_QUERIES, ),
        strides=(stride_dq, ),
        offsets=(0, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0, )
    )

    K_block = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    V_block = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    dK_block = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    dV_block = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)

    for j in tl.range(0, (N_QUERIES + Q_TILE_SIZE - 1) // Q_TILE_SIZE):
        Q_block = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        dO_block = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        L_block = tl.load(L_block_ptr, boundary_check=(0, ), padding_option="zero")
        D_block = tl.load(D_block_ptr, boundary_check=(0, ), padding_option="zero")

        S = tl.dot(Q_block, K_block.T) * tl.cast(scale, tl.float32)
        
        row_index = tl.trans(
            tl.trans(tl.full(S.shape, value=j * Q_TILE_SIZE, dtype=tl.int32)) + \
            tl.arange(0, S.shape[0])[None, :])
        col_index = tl.full(S.shape, value=k_tile_index * K_TILE_SIZE, dtype=tl.int32) + \
            tl.arange(0, S.shape[1])[None, :]
        S = tl.where(
            (row_index < N_QUERIES) & (col_index < N_KEYS) & (row_index >= col_index if is_causual else True),
            S,
            tl.cast(float("-inf"), tl.float32)
        )

        P = tl.exp(S - L_block[:, None])
        dV_block = dV_block + tl.dot(P.to(dO_block.dtype).trans(), dO_block)
        dP = tl.dot(dO_block.to(V_block.dtype), V_block.trans())
        dS = P * (dP - D_block[:, None])
        dK_block = dK_block + tl.dot(dS.to(Q_block.dtype).trans(), Q_block) * tl.cast(scale, tl.float32)

        # advance pointers
        Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
        dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
        L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE, ))
        D_block_ptr = D_block_ptr.advance((Q_TILE_SIZE, ))


    dK_block_ptr = tl.make_block_ptr(
        dK_ptr + batch_index * stride_dkb + head_index * stride_dkh,
        shape=(N_KEYS, D),
        strides=(stride_dkk, stride_dkd),
        offsets=(k_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    tl.store(dK_block_ptr, dK_block.to(K_block.dtype), boundary_check=(0, 1))

    dV_block_ptr = tl.make_block_ptr(
        dV_ptr + batch_index * stride_dvb + head_index * stride_dvh,
        shape=(N_KEYS, D),
        strides=(stride_dvk, stride_dvd),
        offsets=(k_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    tl.store(dV_block_ptr, dV_block.to(V_block.dtype), boundary_check=(0, 1))



@triton.jit
def flash_bwd_kernel_dq(
    Q_ptr, K_ptr, V_ptr,
    dO_ptr, L_ptr, D_ptr,
    dQ_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_lb, stride_lh, stride_lq,
    stride_db, stride_dh, stride_dq,
    stride_dqb, stride_dqh, stride_dqq, stride_dqd,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causual: tl.constexpr
):
    q_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    head_index = tl.program_id(2)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(q_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob + head_index * stride_doh,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(q_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES, ),
        strides=(stride_lq, ),
        offsets=(q_tile_index * Q_TILE_SIZE, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0, )
    )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db + head_index * stride_dh,
        shape=(N_QUERIES, ),
        strides=(stride_dq, ),
        offsets=(q_tile_index * Q_TILE_SIZE, ),
        block_shape=(Q_TILE_SIZE, ),
        order=(0, )
    )


    Q_block = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dO_block = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
    L_block = tl.load(L_block_ptr, boundary_check=(0, ), padding_option="zero")
    D_block = tl.load(D_block_ptr, boundary_check=(0, ), padding_option="zero")

    dQ_block = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

    for j in tl.range(0, (N_KEYS + K_TILE_SIZE - 1) // K_TILE_SIZE):
        
        K_block = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_block = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        S = tl.dot(Q_block, K_block.T) * tl.cast(scale, tl.float32)
        
        row_index = tl.trans(
            tl.trans(tl.full(S.shape, value=q_tile_index * Q_TILE_SIZE, dtype=tl.int32)) + \
            tl.arange(0, S.shape[0])[None, :])
        col_index = tl.full(S.shape, value=j * K_TILE_SIZE, dtype=tl.int32) + \
            tl.arange(0, S.shape[1])[None, :]
        S = tl.where(
            (row_index < N_QUERIES) & (col_index < N_KEYS) & (row_index >= col_index if is_causual else True),
            S,
            tl.cast(float("-inf"), tl.float32)
        )

        P = tl.exp(S - L_block[:, None])
        dP = tl.dot(dO_block.to(V_block.dtype), V_block.trans())
        dS = P * (dP - D_block[:, None])
        dQ_block = dQ_block + tl.dot(dS.to(K_block.dtype), K_block) * tl.cast(scale, tl.float32)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    

    dQ_block_ptr = tl.make_block_ptr(
        dQ_ptr + batch_index * stride_dqb + head_index * stride_dqh,
        shape=(N_QUERIES, D),
        strides=(stride_dqq, stride_dqd),
        offsets=(q_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    tl.store(dQ_block_ptr, dQ_block.to(Q_block.dtype), boundary_check=(0, 1))
