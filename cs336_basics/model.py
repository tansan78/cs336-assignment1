from __future__ import annotations


import torch
import torch.distributed as dist
from jaxtyping import Bool, Float, Int
from torch import Tensor
import einops

from cs336_basics.config import TransformerConfig, get_config
from cs336_basics.flash_attention_multihead_triton import TritonFlashAttention


class SwiGlu(torch.nn.Module):
    def __init__(self, d_model, d_ff, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.d_ff = d_ff

        self.w1 = torch.nn.Parameter(torch.empty(d_ff, d_model))
        self.w2 = torch.nn.Parameter(torch.empty(d_model, d_ff))
        self.w3 = torch.nn.Parameter(torch.empty(d_ff, d_model))

    def init_params(self, num_layers):
        torch.nn.init.normal_(self.w1, mean=0.0, std=(2.0 / self.d_model) ** 0.5)
        torch.nn.init.normal_(self.w2, mean=0.0, std=(1.0 / (self.d_ff * 2.0 * num_layers)) ** 0.5)
        torch.nn.init.normal_(self.w3, mean=0.0, std=(2.0 / self.d_model) ** 0.5)

    def forward(self, in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        """Given the weights of a SwiGLU network, return
        the output of your implementation with these weights.
    
        Args:
            in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.
    
        Returns:
            Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
        """
        gate = SwiGlu.run_silu(
            einops.einsum(in_features, self.w1, '... d_model, d_ff d_model -> ... d_ff')
        )
    
        gate_signal = einops.einsum(in_features, self.w3, '... d_model, d_ff d_model -> ... d_ff')
    
        activation = gate * gate_signal
    
        return einops.einsum(
            activation, self.w2, '... d_ff, d_model d_ff -> ... d_model'
        )

    @staticmethod
    def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
        """Given a tensor of inputs, return the output of applying SiLU
        to each element.

        Args:
            in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

        Returns:
            Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
            SiLU to each element.
        """
        return in_features / (1 + torch.exp(-1 * in_features))

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model, eps, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.eps = eps

        self.param = torch.nn.Parameter(torch.ones(d_model))

    def init_params(self):
        pass

    def forward(self, in_features: Float[Tensor, " ... d_model"]):
        in_features = in_features.to(torch.float32)
        rms_a = torch.sqrt(
            einops.reduce(
                einops.einsum(in_features, in_features, '... d_model, ... d_model -> ... d_model'),
                '... d_model -> ... 1', 'sum'
            ) / self.d_model + self.eps
        )
    
        rms_norm = einops.einsum(in_features, self.param, '... d_model, d_model -> ... d_model') \
            / rms_a
    
        return rms_norm.to(torch.bfloat16)


class ROPE:
    def __init__(self, d_k, theta, max_seq_len, device):
        self.device = device

        base = 1 / (theta ** (torch.arange(start=0, end=d_k, step=2, dtype=torch.int32, device=device) / d_k))
        # (max_seq_len, d_k // 2)
        theta_matrix = torch.outer(
            torch.arange(start=0, end=max_seq_len, step=1, dtype=torch.float32, device=device),
            base
        )
        self.cos = torch.cos(theta_matrix)
        self.sin = torch.sin(theta_matrix)

    def run(self,
            in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
            token_positions: Int[Tensor, " ... sequence_length"] | None = None):
        sequence_length = in_query_or_key.shape[-2]
        if token_positions is None:
            token_positions = \
            torch.arange(start=0, end=sequence_length, step=1, dtype=torch.int, device=self.device).unsqueeze(0)
        
        # separate even and odd elements
        even_in_query_or_key = in_query_or_key[..., 0::2]
        odd_in_query_or_key = in_query_or_key[..., 1::2]
    
        even_result = even_in_query_or_key * self.cos[token_positions, :] \
            - odd_in_query_or_key * self.sin[token_positions, :]
        odd_result = even_in_query_or_key * self.sin[token_positions, :] \
            + odd_in_query_or_key * self.cos[token_positions, :]
        
        return torch.stack((even_result, odd_result), dim=-1).flatten(start_dim=-2).to(in_query_or_key.dtype)


class SelfAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads, rope, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.num_heads = num_heads
        torch._assert(d_model % num_heads == 0, f'd_model ({d_model}) must be multiple of num_heads ({num_heads})')

        self.rope = rope

        self.q_proj = torch.nn.Parameter(torch.empty(d_model, d_model))
        self.k_proj = torch.nn.Parameter(torch.empty(d_model, d_model))
        self.v_proj = torch.nn.Parameter(torch.empty(d_model, d_model))
        self.output_proj = torch.nn.Parameter(torch.empty(d_model, d_model))

    def init_params(self, num_layers):
        qk_weight_std = (1.0 / self.d_model) ** 0.5
        
        torch.nn.init.normal_(self.q_proj, mean=0.0, std=qk_weight_std)
        torch.nn.init.normal_(self.k_proj, mean=0.0, std=qk_weight_std)
        torch.nn.init.normal_(self.v_proj, mean=0.0, std=qk_weight_std)
        torch.nn.init.normal_(self.output_proj, mean=0.0, std=(1.0 / (self.d_model * 2.0 * num_layers)) ** 0.5)

    def forward(self, in_features: Float[Tensor, " ... sequence_length d_model"]) \
        -> Float[Tensor, " ... sequence_length d_model"]:
        qkv_weights = torch.stack([self.q_proj, self.k_proj, self.v_proj])
        # FLOPS: batch_size * 3 * (2 * sequence_length * d_model * d_model)
        qkv = einops.einsum(in_features, qkv_weights, 
                            ' ... sequence_length d_model, stack h_dkv d_model -> ... sequence_length stack h_dkv')
        
        # ... num_heads sequence_length  head_dim
        Q = einops.rearrange(qkv[..., 0, :], 
                                '... sequence_length (num_heads d_k) -> ... num_heads sequence_length d_k', num_heads=self.num_heads)
        K = einops.rearrange(qkv[..., 1, :], 
                                '... sequence_length (num_heads d_k) -> ... num_heads sequence_length d_k', num_heads=self.num_heads)
        V = einops.rearrange(qkv[..., 2, :], 
                                '... sequence_length (num_heads d_v) -> ... num_heads sequence_length d_v', num_heads=self.num_heads)
        
        # ... num_heads sequence_length d_v
        Q_with_rope = self.rope.run(Q)
        K_with_rope = self.rope.run(K) 
    
        if get_config().pipeline_config.use_sdpa_kernel:
            sdpa = TritonFlashAttention.apply(Q_with_rope, K_with_rope, V, True)
        else:
            seq_len = Q.shape[-2]
            mask = torch.triu(
                torch.ones((*Q.shape[:-1], seq_len), dtype=torch.bool, device=in_features.device))\
                    .transpose(-1, -2)
            # ... num_heads sequence_length d_v
            sdpa = SelfAttention.run_scaled_dot_product_attention(Q_with_rope, K_with_rope, V, mask)
    
        # ...  sequence_length num_heads d_v
        mha = einops.rearrange(sdpa, '... num_heads sequence_length d_v -> ... sequence_length (num_heads d_v)', num_heads=self.num_heads)
    
        # FLOPS: batch_size * (2 * sequence_length * d_model * d_model)
        return einops.einsum(
            self.output_proj, mha, 'd_model h_dv, ... sequence_length h_dv -> ... sequence_length d_model'
        )

    @staticmethod
    def run_scaled_dot_product_attention(
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys d_k"],
        V: Float[Tensor, " ... keys d_v"],
        mask: Bool[Tensor, " ... queries keys"] | None = None,
    ) -> Float[Tensor, " ... queries d_v"]:
        """
        Given key (K), query (Q), and value (V) tensors, return
        the output of your scaled dot product attention implementation.

        Args:
            Q (Float[Tensor, " ... queries d_k"]): Query tensor
            K (Float[Tensor, " ... keys d_k"]): Key tensor
            V (Float[Tensor, " ... keys d_v"]): Values tensor
            mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
        Returns:
            Float[Tensor, " ... queries d_v"]: Output of SDPA
        """
        d_k = Q.shape[-1]
        # FLOPS: batch_size * num_head * (2 * sequence_length * sequence_length * (d_model / num_head))
        qk = einops.einsum(Q, K, '... queries d_k, ... keys d_k -> ... queries keys') / (d_k ** 0.5)
        masked_qk = torch.where(mask, qk, -torch.inf)

        normalized_qk = SelfAttention.run_softmax(masked_qk, dim=-1)
        # FLOPS: batch_size * num_head * (2 * sequence_length * sequence_length * (d_model / num_head))
        return einops.einsum(normalized_qk, V, '... queries keys, ... keys d_v -> ... queries d_v')

    @staticmethod
    def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
        """
        Given a tensor of inputs, return the output of softmaxing the given `dim`
        of the input.

        Args:
            in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
            dim (int): Dimension of the `in_features` to apply softmax to.

        Returns:
            Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
            softmax normalizing the specified `dim`.
        """
        leveled_in_features = in_features - torch.max(in_features, dim=dim, keepdim=True)[0]
        exp_val = torch.exp(leveled_in_features)
        return exp_val / torch.sum(exp_val, dim=dim, keepdim=True)


class Transformer(torch.nn.Module):
    def __init__(self, config: TransformerConfig, rope, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.config = config

        self.attn = SelfAttention(self.config.d_model, self.config.num_heads, rope)
        self.ln1 = RMSNorm(self.config.d_model, self.config.eps)
        self.ffn = SwiGlu(self.config.d_model, self.config.d_ff)
        self.ln2 = RMSNorm(self.config.d_model, self.config.eps)

        self.forward_ln = self._forward
        if get_config().pipeline_config.compile_model:
            self.forward_ln = torch.compile(self.forward_ln)

    def init_params(self):
        self.attn.init_params(self.config.num_layers)
        self.ln1.init_params()
        self.ffn.init_params(self.config.num_layers)
        self.ln2.init_params()

    def forward(self, in_features: Float[Tensor, " batch sequence_length d_model"]):
        return self.forward_ln(in_features)

    def _forward(self, in_features: Float[Tensor, " batch sequence_length d_model"]):
        rmsnorm = self.ln1(in_features)
        mha = self.attn(rmsnorm)

        combined = in_features + mha
        rmsnorm2 = self.ln2(combined)
        swiglu = self.ffn(rmsnorm2)

        return combined + swiglu


class Embedding(torch.nn.Module):
    def __init__(self, vocab_size, d_model, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.table = torch.nn.Parameter(torch.empty(vocab_size, d_model))

        self.forward_ln = self._forward
        if get_config().pipeline_config.compile_model:
            self.forward_ln = torch.compile(self.forward_ln)

    def init_params(self):
        torch.nn.init.normal_(self.table, std=0.02)

    def forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]):
        return self.forward_ln(in_indices)

    def _forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]):
        return self.table[in_indices.to(torch.int)]


class LMHead(torch.nn.Module):
    def __init__(self, params: Float[Tensor, " vocab_size, d_model"], *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.params = params

        self.forward_ln = self._forward
        if get_config().pipeline_config.compile_model:
            self.forward_ln = torch.compile(self.forward_ln)

    def init_params(self):
        pass

    def forward(self, embs):
        return self.forward_ln(embs)

    def _forward(self, embs):
        return einops.einsum(embs, self.params, 
                            'batch_size sequence_length d_model, vocab_size d_model -> batch_size sequence_length vocab_size')


class TransformerLM(torch.nn.Module):
    def __init__(self, config: TransformerConfig, rope, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.config = config

        self.token_embeddings = Embedding(config.vocab_size, config.d_model)

        self.layers = torch.nn.ModuleList()
        for _ in range(self.config.num_layers):
            layer = Transformer(config, rope)
            self.layers.append(layer)

        self.ln_final = RMSNorm(self.config.d_model, self.config.eps)
        self.lm_head = LMHead(self.token_embeddings.table)
        
    def init_params(self):
        # other ranks will synchronize from rank 0
        if (not dist.is_initialized()) or torch.distributed.get_rank() == 0:
            self.token_embeddings.init_params()
            for t in self.layers:
                t.init_params()
            self.ln_final.init_params()
            self.lm_head.init_params()
        
    def forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]) \
        -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        embs = self.token_embeddings(in_indices)

        for layer in self.layers:
            embs = layer(embs)

        normalized = self.ln_final(embs)
        voc_output = self.lm_head(normalized)

        return voc_output
