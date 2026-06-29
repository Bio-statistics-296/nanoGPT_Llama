"""
Llama-style Language Model with MoE, GQA, RoPE, SwiGLU, and KV Cache.

Architecture (from Llama family):
  - RMSNorm (instead of LayerNorm)
  - RoPE rotary position embeddings (instead of learned absolute positions)
  - Grouped Query Attention: fewer K/V heads than Q heads
  - SwiGLU gated FFN (instead of GELU MLP)
  - MoE (Mixture of Experts): replaces FFN on specified layers
  - KV Cache for inference (training uses teacher forcing, no cache)

Config key differences from GPT:
  block_size=2048  (was 1024)
  bias=False        (was True)
  n_kv_head=4       (new: K/V heads for GQA)
  use_moe=True      (new: enable MoE)
  num_experts=8     (new: total experts per MoE layer)
  moe_top_k=2       (new: active experts per token)
  moe_layers=None   (new: which layers use MoE; None=every other, skip first/last)
"""

import math
import inspect
from dataclasses import dataclass, field
from typing import Optional, List

import torch
import torch.nn as nn
from torch.nn import functional as F


# ──────────────────────────────────────────────────────────────────────────────
# RMSNorm — Llama-style normalization
# ──────────────────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Llama uses this instead of LayerNorm — no mean subtraction, no bias.
    """
    def __init__(self, ndim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


# ──────────────────────────────────────────────────────────────────────────────
# RoPE — Rotary Position Embedding (pre-compute + apply)
# ──────────────────────────────────────────────────────────────────────────────

def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos and sin tables for RoPE.
    Returns (cos, sin), each of shape (max_seq_len, head_dim).
    Values are pairwise-interleaved: [cos0, cos0, cos1, cos1, ...] for complex rotation.
    """
    # frequency for each pair of dimensions
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    # position index
    pos = torch.arange(max_seq_len).float()
    # (max_seq_len, head_dim/2)
    angles = torch.outer(pos, freqs)
    # duplicate each to pair dimension indices: (max_seq_len, head_dim)
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input. Used in RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0
) -> torch.Tensor:
    """
    Apply rotary position embedding to x.
    x:      (B, n_head, T, head_dim)  or  (B, n_kv_head, T, head_dim)
    cos:    (max_seq_len, head_dim)
    sin:    (max_seq_len, head_dim)
    offset: position offset for incremental generation (KV cache mode).
            When T=1 and offset=50, applies position 50's rotation.
    """
    T = x.shape[2]
    start, end = offset, offset + T
    return x * cos[None, None, start:end, :] + rotate_half(x) * sin[None, None, start:end, :]


# ──────────────────────────────────────────────────────────────────────────────
# GQA — Grouped Query Attention with RoPE + optional KV Cache
# ──────────────────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-Head / Grouped-Query Attention with RoPE and optional KV Cache.
    Q uses n_head heads, K and V use n_kv_head heads (n_kv_head <= n_head).
    """
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        assert config.n_head % config.n_kv_head == 0, "n_head must be divisible by n_kv_head"

        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head  # Q heads per KV head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # Q projection: full number of heads
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=config.bias)
        # K, V projections: reduced number of heads (GQA)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias)
        # Output projection
        self.o_proj = nn.Linear(config.n_head * self.head_dim, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Flash Attention (PyTorch >= 2.0)
        self.flash = hasattr(F, 'scaled_dot_product_attention')

        # KV Cache state (inference only, not a parameter)
        self.kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """
        Expand K or V from (B, n_kv_head, T, head_dim) → (B, n_head, T, head_dim)
        by repeating each KV head n_rep times.
        """
        if self.n_rep == 1:
            return kv
        B, n_kv, T, hd = kv.shape
        kv = kv[:, :, None, :, :].expand(B, n_kv, self.n_rep, T, hd)
        # (B, n_kv, n_rep, T, hd) → (B, n_head, T, hd)
        return kv.reshape(B, n_kv * self.n_rep, T, hd)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        use_cache: bool = False, pos_offset: int = 0
    ) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)  # (B, T, n_head * head_dim)
        k = self.k_proj(x)  # (B, T, n_kv_head * head_dim)
        v = self.v_proj(x)  # (B, T, n_kv_head * head_dim)

        # Reshape to multi-head: (B, n_head, T, head_dim) or (B, n_kv_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K (with position offset for KV cache mode)
        q = apply_rotary_emb(q, cos, sin, offset=pos_offset)
        k = apply_rotary_emb(k, cos, sin, offset=pos_offset)

        # ── KV Cache (inference only) ──
        if use_cache and self.kv_cache is not None:
            k_cache, v_cache = self.kv_cache
            k = torch.cat([k_cache, k], dim=2)  # concat along T dim
            v = torch.cat([v_cache, v], dim=2)
        if use_cache:
            self.kv_cache = (k, v)

        # Expand K, V to full n_head for attention computation
        k_expanded = self._repeat_kv(k)
        v_expanded = self._repeat_kv(v)

        # Attention
        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k_expanded, v_expanded,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Manual attention (fallback)
            scale = 1.0 / math.sqrt(self.head_dim)
            att = q @ k_expanded.transpose(-2, -1) * scale
            causal_mask = torch.triu(
                torch.ones(T, k_expanded.size(2), dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            att = att.masked_fill(causal_mask[None, None, :T, :], float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v_expanded

        # Reassemble heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.resid_dropout(self.o_proj(y))
        return y

    def reset_kv_cache(self):
        """Clear KV cache. Call at start of each generation sequence."""
        self.kv_cache = None


# ──────────────────────────────────────────────────────────────────────────────
# SwiGLU — Llama-style gated FFN (dense block)
# ──────────────────────────────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    """
    SiLU-gated linear unit:  down( SiLU(gate(x)) * up(x) )
    hidden_dim defaults to 8/3 * n_embd, matching ~same params as 4× MLP.
    """
    def __init__(self, config):
        super().__init__()
        hidden_dim = config.hidden_dim or int(8 / 3 * config.n_embd)
        # round to nearest multiple of 64 for efficiency
        hidden_dim = ((hidden_dim + 63) // 64) * 64

        self.gate_proj = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.up_proj   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.down_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout   = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up   = self.up_proj(x)
        return self.dropout(self.down_proj(gate * up))


# ──────────────────────────────────────────────────────────────────────────────
# MoE — Mixture of Experts (replaces SwiGLU on selected layers)
# ──────────────────────────────────────────────────────────────────────────────

class MoELayer(nn.Module):
    """
    Sparse Mixture of Experts with top-k routing.

    Each token is routed to moe_top_k experts via a learned router.
    Load-balancing auxiliary loss encourages uniform expert usage.

    Reference: Switch Transformer (Fedus et al.), Mixtral (Jiang et al.)
    """
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.moe_top_k
        self.aux_loss_alpha = config.aux_loss_alpha

        # Each expert is a full SwiGLU block
        self.experts = nn.ModuleList([
            SwiGLU(config) for _ in range(config.num_experts)
        ])
        # Router: d_model → num_experts
        self.router = nn.Linear(config.n_embd, config.num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            output: (B, T, C) combined expert outputs
            aux_loss: scalar, load-balancing auxiliary loss
        """
        B, T, C = x.shape
        x_flat = x.view(-1, C)  # (B*T, C)

        # Router logits
        router_logits = self.router(x_flat)  # (B*T, num_experts)

        # Top-k selection
        top_k_logits, top_k_indices = router_logits.topk(self.top_k, dim=-1)
        # Router weights: softmax over selected experts only
        top_k_weights = F.softmax(top_k_logits, dim=-1, dtype=torch.float32).to(x.dtype)

        # ── Per-expert dispatch ──
        output = torch.zeros_like(x_flat)
        for expert_idx in range(self.num_experts):
            # Find tokens routed to this expert
            expert_mask = (top_k_indices == expert_idx).any(dim=-1)  # (B*T,)
            if not expert_mask.any():
                continue

            # Get the weight position for each token
            token_indices = expert_mask.nonzero(as_tuple=True)[0]
            # For each token, find which rank among its top-k this expert holds
            expert_positions = (top_k_indices[token_indices] == expert_idx).float().argmax(dim=-1)
            expert_weights = top_k_weights[token_indices, expert_positions]

            # Forward through expert
            expert_input = x_flat[token_indices]
            expert_output = self.experts[expert_idx](expert_input)
            # Weighted sum
            output[token_indices] += expert_output * expert_weights.unsqueeze(-1)

        output = output.view(B, T, C)

        # ── Load-balancing auxiliary loss ──
        # f_i: fraction of tokens dispatched to expert i
        # P_i: average router probability assigned to expert i
        with torch.no_grad():
            # One-hot dispatch: which expert(s) each token went to
            dispatch = torch.zeros(B * T, self.num_experts, device=x.device)
            dispatch.scatter_(1, top_k_indices, 1.0)
            f_i = dispatch.float().mean(dim=0)  # (num_experts,)
        # Router softmax probs
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        P_i = router_probs.mean(dim=0)  # (num_experts,)
        # aux_loss = num_experts * sum(f_i * P_i)
        aux_loss = self.num_experts * (f_i * P_i).sum()

        return output, aux_loss


# ──────────────────────────────────────────────────────────────────────────────
# LlamaBlock — one transformer block (Attention + FFN/MoE)
# ──────────────────────────────────────────────────────────────────────────────

class LlamaBlock(nn.Module):
    """
    Pre-RMSNorm transformer block:
        x = x + Attn(RMSNorm(x))
        x = x + FFN(RMSNorm(x))
    where FFN is either SwiGLU (dense) or MoELayer (sparse).
    """
    def __init__(self, layer_idx: int, config):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.n_embd)
        self.ffn_norm  = RMSNorm(config.n_embd)
        self.attn      = CausalSelfAttention(config)

        # Decide whether this layer uses MoE
        use_moe = config.use_moe and (
            config.moe_layers is None or layer_idx in config.moe_layers
        )
        if use_moe:
            self.ffn = MoELayer(config)
        else:
            self.ffn = SwiGLU(config)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        use_cache: bool = False, pos_offset: int = 0
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns (x, aux_loss).  aux_loss is None for dense FFN layers.
        """
        x = x + self.attn(self.attn_norm(x), cos, sin, use_cache=use_cache, pos_offset=pos_offset)

        ffn_out = self.ffn(self.ffn_norm(x))
        if isinstance(ffn_out, tuple):
            # MoE returns (output, aux_loss)
            ffn_output, aux_loss = ffn_out
            x = x + ffn_output
            return x, aux_loss
        else:
            # Dense SwiGLU returns just output
            x = x + ffn_out
            return x, None


# ──────────────────────────────────────────────────────────────────────────────
# LlamaConfig
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LlamaConfig:
    block_size: int = 2048
    vocab_size: int = 50304       # GPT-2 vocab padded to multiple of 64
    n_layer: int = 12
    n_head: int = 12              # number of query heads
    n_kv_head: int = 4            # number of key/value heads (GQA: ≤ n_head)
    n_embd: int = 768
    hidden_dim: int = None        # FFN hidden dim; None → auto 8/3 * n_embd
    dropout: float = 0.0
    bias: bool = False            # Llama: no bias in linear/ norm layers

    # RoPE
    rope_theta: float = 10000.0

    # MoE
    use_moe: bool = False
    num_experts: int = 8
    moe_top_k: int = 2
    moe_layers: Optional[List[int]] = None  # None → every other layer, skip first & last
    aux_loss_alpha: float = 0.01

    def __post_init__(self):
        """Auto-compute MoE layers if enabled but not specified."""
        if self.use_moe and self.moe_layers is None:
            # Every other layer, skip layer 0 and the last layer.
            # For very shallow models (n_layer <= 3), at least put MoE on layer 1.
            if self.n_layer <= 2:
                self.moe_layers = [1]
            elif self.n_layer == 3:
                self.moe_layers = [1]
            else:
                self.moe_layers = [
                    i for i in range(1, self.n_layer - 1) if i % 2 == 1
                ]


# ──────────────────────────────────────────────────────────────────────────────
# Llama — top-level model
# ──────────────────────────────────────────────────────────────────────────────

class Llama(nn.Module):

    def __init__(self, config: LlamaConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        assert config.n_head % config.n_kv_head == 0, \
            f"n_head ({config.n_head}) must be divisible by n_kv_head ({config.n_kv_head})"

        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([
                LlamaBlock(layer_idx=i, config=config)
                for i in range(config.n_layer)
            ]),
            ln_f = RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: token embedding weights = lm_head weights
        self.transformer.wte.weight = self.lm_head.weight

        # Precompute RoPE frequencies — stored as buffer so they move with .to(device)
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rope_freqs(head_dim, config.block_size, config.rope_theta)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

        # Init weights
        self.apply(self._init_weights)
        # Scaled init for residual projection weights (GPT-2 style)
        for pn, p in self.named_parameters():
            if pn.endswith('o_proj.weight') or pn.endswith('down_proj.weight'):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # Report
        n_params = self.get_num_params()
        print(f"Llama model: {n_params/1e6:.2f}M parameters")
        if config.use_moe:
            n_active = self.get_num_params(moe_active_only=True)
            print(f"  (MoE active: ~{n_active/1e6:.2f}M parameters per token)")

    def get_num_params(self, non_embedding: bool = True, moe_active_only: bool = False):
        """
        non_embedding: subtract position embedding params (no wpe in Llama, so
                       only vocab embedding subtracted — but weight tying means
                       vocab embedding doubles as lm_head, so we keep it).
        moe_active_only: count only top_k experts per MoE layer instead of all.
        """
        if moe_active_only:
            n = 0
            for name, p in self.named_parameters():
                # Skip inactive experts
                if '.experts.' in name:
                    expert_idx = int(name.split('.experts.')[1].split('.')[0])
                    if expert_idx >= self.config.moe_top_k:
                        continue
                n += p.numel()
            return n

        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
        use_cache: bool = False, pos_offset: int = 0
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        idx:        (B, T) token indices
        targets:    (B, T) optional target indices for loss computation
        use_cache:  enable KV cache for incremental inference
        pos_offset: starting position for RoPE (used in incremental generation)
        Returns (logits, loss).  Loss already includes MoE auxiliary loss.
        """
        B, T = idx.shape
        device = idx.device
        assert T <= self.config.block_size, \
            f"Sequence length {T} > block_size {self.config.block_size}"

        # Token embeddings only — no position embeddings (RoPE handles position)
        x = self.transformer.wte(idx)
        x = self.transformer.drop(x)

        # RoPE cos/sin buffers (full max_seq_len)
        cos = self.rope_cos.to(dtype=x.dtype)
        sin = self.rope_sin.to(dtype=x.dtype)

        # Forward through blocks
        total_aux_loss = torch.tensor(0.0, device=device)
        for block in self.transformer.h:
            x, aux_loss = block(x, cos, sin, use_cache=use_cache, pos_offset=pos_offset)
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            loss = ce_loss + self.config.aux_loss_alpha * total_aux_loss
        else:
            # Inference: only compute logits for last position
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    def reset_kv_cache(self):
        """Clear KV caches in all attention layers. Call at start of generation."""
        for block in self.transformer.h:
            block.attn.reset_kv_cache()

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """AdamW optimizer with weight decay only on 2D+ parameters."""
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]

        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"  decayed params: {len(decay_params)} tensors, {num_decay:,} values")
        print(f"  non-decayed params: {len(nodecay_params)} tensors, {num_nodecay:,} values")

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"  fused AdamW: {use_fused}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """
        Estimate Model FLOPs Utilization in A100 bfloat16 peak FLOPS.
        Rough approximation — SwiGLU/MoE FLOPs differ from vanilla GPT.
        """
        N = self.get_num_params()
        if self.config.use_moe:
            N = self.get_num_params(moe_active_only=True)
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0 / dt)
        flops_promised = 312e12  # A100 bfloat16 peak
        return flops_achieved / flops_promised

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive generation with KV Cache.
        idx: (B, T) conditioning sequence
        Returns: (B, T + max_new_tokens)
        """
        self.reset_kv_cache()

        # Crop prompt if longer than block_size
        if idx.size(1) > self.config.block_size:
            idx = idx[:, -self.config.block_size:]

        # ── Step 1: process the prompt ──
        if idx.size(1) > 0:
            _ = self(idx, use_cache=True)
            # KV cache now holds K/V for all prompt tokens

        # ── Step 2: generate one token at a time ──
        for step in range(max_new_tokens):
            # Forward only the newest single token with the correct absolute position
            idx_last = idx[:, -1:]   # (B, 1)
            current_pos = idx.size(1) - 1  # absolute position

            # If we've exceeded block_size, reset cache and re-encode context window
            if current_pos >= self.config.block_size:
                self.reset_kv_cache()
                context = idx[:, -self.config.block_size:]
                _ = self(context, use_cache=True)
                idx_last = idx[:, -1:]
                current_pos = self.config.block_size - 1

            logits, _ = self(idx_last, use_cache=True, pos_offset=current_pos)

            # Pluck last position, scale by temperature
            logits = logits[:, -1, :] / temperature

            # Optional top-k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        self.reset_kv_cache()
        return idx
