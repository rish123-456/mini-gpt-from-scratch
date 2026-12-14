"""
A GPT-style decoder-only transformer, written from scratch.

Everything that matters is implemented by hand so it can be read and explained:
  * multi-head causal self-attention (manual softmax(QK^T / sqrt(d)) V)
  * Rotary Position Embeddings (RoPE) or learned absolute position embeddings
  * pre-LayerNorm residual blocks with a GELU MLP
  * weight tying between the token embedding and the output head
  * a KV cache for fast autoregressive generation
  * temperature / top-k / top-p (nucleus) sampling
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 256        # maximum context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False           # bias in Linear / LayerNorm layers
    pos_emb: str = "rope"        # "rope" or "learned"
    use_flash: bool = False      # use torch's fused attention kernel instead of the manual one

    def to_dict(self) -> dict:
        return asdict(self)


class LayerNorm(nn.Module):
    """LayerNorm with an optional bias (PyTorch's version always has one)."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


# --------------------------------------------------------------------------- #
# Rotary position embeddings
# --------------------------------------------------------------------------- #

def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (max_len, head_dim // 2)."""
    assert head_dim % 2 == 0, "RoPE needs an even head dimension"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int) -> torch.Tensor:
    """Rotate pairs of channels of x (B, H, T, D) by position-dependent angles.

    Each pair (x[2i], x[2i+1]) is treated as a 2-D vector and rotated by
    angle pos * theta_i. The dot product q·k then depends only on the
    *relative* distance between the two positions.
    """
    T = x.size(-2)
    cos = cos[start:start + T].to(x.dtype)   # (T, D/2)
    sin = sin[start:start + T].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


# --------------------------------------------------------------------------- #
# KV cache
# --------------------------------------------------------------------------- #

class KVCache:
    """Stores the keys and values of every token seen so far, for one layer.

    Without a cache, generating token t recomputes K and V for all t previous
    tokens (O(t) work per layer per step). With it, only the new token's
    K and V are computed and appended.
    """

    def __init__(self):
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    def update(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
        return self.k, self.v


# --------------------------------------------------------------------------- #
# Transformer blocks
# --------------------------------------------------------------------------- #

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.use_rope = cfg.pos_emb == "rope"
        self.use_flash = cfg.use_flash
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        if self.use_rope:
            cos, sin = precompute_rope(self.head_dim, cfg.block_size)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, cache: Optional[KVCache] = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, D)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        past = cache.length if cache is not None else 0
        if self.use_rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin, past)
            k = apply_rope(k, self.rope_cos, self.rope_sin, past)
        if cache is not None:
            k, v = cache.update(k, v)
        S = k.size(2)  # total number of keys = past + T

        # query i (absolute position past+i) may attend to keys j <= past+i
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=past)

        if self.use_flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, H, T, S)
            att = att.masked_fill(~mask, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_drop(att)
            y = att @ v                                                    # (B, H, T, D)

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # concatenate heads
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache: Optional[KVCache] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cache)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.pos_emb in ("rope", "learned")
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying: the same matrix maps tokens -> vectors and vectors -> logits
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 trick: scale the residual output projections by 1/sqrt(2 * n_layer)
        # so the variance of the residual stream does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        caches: Optional[List[KVCache]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        offset = caches[0].length if caches is not None else 0
        assert offset + T <= self.cfg.block_size, (
            f"sequence length {offset + T} exceeds block_size {self.cfg.block_size}"
        )

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(offset, offset + T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    # ------------------------------------------------------------------ #
    # Optimiser
    # ------------------------------------------------------------------ #

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95)) -> torch.optim.AdamW:
        """Weight decay only on matrices (Linear / Embedding weights), not on biases or norms."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #

    @staticmethod
    def sample_next(logits: torch.Tensor, temperature: float = 1.0,
                    top_k: Optional[int] = None, top_p: Optional[float] = None) -> torch.Tensor:
        """Pick the next token from logits of shape (B, V)."""
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)          # greedy
        logits = logits / temperature
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            # drop a token if the tokens ranked above it already cover top_p of the mass
            remove = (cum - probs) > top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None, top_p: Optional[float] = None,
                 use_cache: bool = True) -> torch.Tensor:
        was_training = self.training
        self.eval()
        bs = self.cfg.block_size
        caches: Optional[List[KVCache]] = None
        for _ in range(max_new_tokens):
            if not use_cache:
                logits, _ = self(idx[:, -bs:])
            elif caches is None or caches[0].length >= bs:
                # (re)fill the cache from the last block_size tokens
                caches = [KVCache() for _ in self.blocks]
                logits, _ = self(idx[:, -bs:], caches=caches)
            else:
                # only the newest token goes through the network
                logits, _ = self(idx[:, -1:], caches=caches)
            nxt = self.sample_next(logits[:, -1, :], temperature, top_k, top_p)
            idx = torch.cat([idx, nxt], dim=1)
        if was_training:
            self.train()
        return idx
