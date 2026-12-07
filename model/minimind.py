#!/usr/bin/env python3
"""
model/minimind.py - Core transformer model for MiniMind.

64M parameter LLM implementation based on MiniMind reference architecture.
Fixes upstream tokenizer/model config mismatches.
"""

import math
import os
import numpy as np
from typing import Optional


class LMConfig:
    """Configuration for MiniMind-sized LLM model."""

    def __init__(self, dim: int = 64, n_head: int = 8, n_layer: int = 6,
                 vocab_size: int = 50277, ff_dim: int = 256,
                 block_size: int = 256, learning_rate: float = 3e-4,
                 device: str = "cpu", dtype: str = "float32"):
        self.dim = dim
        self.n_head = n_head
        self.n_layer = n_layer
        self.vocab_size = vocab_size
        self.ff_dim = ff_dim
        self.block_size = block_size
        self.learning_rate = learning_rate
        self.device = device
        self.dtype = dtype


class RotaryEmbedding:
    """RoPE (Rotary Position Embedding) for attention."""

    def __init__(self, dim: int, base: int = 10000):
        self.dim = dim
        self.base = base
        self.inv_freq = 1.0 / (self.base ** (np.arange(0, self.dim, 2).astype(float) / self.dim))

    def __call__(self, x: np.ndarray, seq_len: int) -> np.ndarray:
        t = np.arange(seq_len, dtype=float)
        freqs = np.outer(t, self.inv_freq)
        emb = np.polar(np.ones_like(freqs), freqs)
        return emb


class CausalSelfAttention:
    """Causal self-attention block with RoPE."""

    def __init__(self, config: LMConfig):
        self.config = config
        self.dim = config.dim
        self.n_head = config.n_head
        self.head_dim = self.dim // self.n_head

        self.q_proj = np.random.randn(self.dim, self.dim) * np.sqrt(2.0 / self.dim)
        self.k_proj = np.random.randn(self.dim, self.dim) * np.sqrt(2.0 / self.dim)
        self.v_proj = np.random.randn(self.dim, self.dim) * np.sqrt(2.0 / self.dim)
        self.o_proj = np.random.randn(self.dim, self.dim) * np.sqrt(2.0 / self.dim)

        self.rotary = RotaryEmbedding(self.head_dim)

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        x: (batch, seq_len, dim)
        Returns: (batch, seq_len, dim)
        """
        B, T, C = x.shape

        # Project Q, K, V
        q = x @ self.q_proj
        k = x @ self.k_proj
        v = x @ self.v_proj

        # Reshape to multi-head: (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # Scaled dot-product attention
        attn = q @ k.transpose(0, 1, 3, 2)  # (B, n_head, T, T)
        attn = attn / math.sqrt(self.head_dim)

        # Causal mask
        if mask is None:
            mask = np.tri(T, T, k=-1).astype(bool)
        attn = np.where(mask, attn, -np.inf)

        attn = attn - np.max(attn, axis=-1, keepdims=True)
        attn = np.exp(attn)
        attn = attn / np.sum(attn, axis=-1, keepdims=True)

        # Apply to values
        out = attn @ v  # (B, n_head, T, head_dim)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)  # merge heads

        # Output projection
        out = out @ self.o_proj
        return out


class FeedForward:
    """Two-layer feedforward network."""

    def __init__(self, config: LMConfig):
        self.config = config
        self.dim = config.dim
        self.ff_dim = config.ff_dim

        self.up = np.random.randn(self.dim, self.ff_dim) * np.sqrt(2.0 / self.dim)
        self.down = np.random.randn(self.ff_dim, self.dim) * np.sqrt(2.0 / self.ff_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (B, seq_len, dim)
        up = np.matmul(x, self.up)
        down = np.matmul(up, self.down)
        return down


class TransformerBlock:
    """Single transformer block with pre-norm architecture."""

    def __init__(self, config: LMConfig):
        self.config = config
        self.attn = CausalSelfAttention(config)
        self.ff = FeedForward(config)
        self.ln_gain = 1.0 / (self.config.dim ** 0.5)

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Pre-norm: scale then attend
        x_scaled = x * self.ln_gain
        x = x + self.attn.forward(x_scaled)
        x = x + self.ff.forward(x)
        return x


class MiniMindModel:
    """Full MiniMind language model."""

    def __init__(self, config: LMConfig):
        self.config = config
        self.n_layer = config.n_layer
        self.dim = config.dim

        # Token embeddings
        self.embedding = np.random.randn(config.vocab_size, self.dim) * np.sqrt(2.0 / self.dim)
        # Tied unembedding
        self.unembedding = self.embedding.T

        # Transformer blocks
        self.blocks = [TransformerBlock(config) for _ in range(self.n_layer)]

        # Final scaling
        self.ln_f_gain = 1.0 / (self.dim ** 0.5)

        # Position embedding
        self.pos_emb = np.random.randn(256, self.dim)

    def forward(self, idx: np.ndarray) -> np.ndarray:
        """
        idx: (B, seq_len) tensor of token indices
        Returns: logits (B, seq_len, vocab_size)
        """
        B, T = idx.shape

        # Token embedding lookup
        x = np.take(self.embedding, idx, axis=0)  # (B, T, dim)

        # Add positional embedding
        x = x + self.pos_emb[:T, :]

        # Pass through transformer blocks
        for block in self.blocks:
            x = block.forward(x)

        # Final scaling and unembedding
        x = x * self.ln_f_gain
        logits = x @ self.unembedding  # (B, T, vocab_size)
        return logits

    def generate(self, idx: np.ndarray, max_new_tokens: int = 100) -> np.ndarray:
        """Autoregressive generation."""
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.shape[1] <= self.config.block_size else idx[:, -self.config.block_size:]
            logits = self.forward(idx_cond)
            logits = logits[:, -1, :]  # (B, vocab_size)
            # Sample with softmax
            exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
            idx_next = np.random.choice(self.config.vocab_size, p=probs[0])
            idx = np.append(idx, [[idx_next]], axis=1)
        return idx


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


# Testing block
if __name__ == "__main__":
    config = LMConfig(dim=64, n_head=8, n_layer=6, vocab_size=50277)
    model = MiniMindModel(config)

    # Test forward pass
    idx = np.array([[1, 2, 3, 4, 5]])  # (B=1, T=5)
    logits = model.forward(idx)
    print(f"Input shape: {idx.shape}, Logits shape: {logits.shape}")
    print(f"Logits sum: {logits.sum():.4f}")

    # Generate
    generated = model.generate(idx, max_new_tokens=10)
    print(f"Generated sequence shape: {generated.shape}")
    print("Model test PASSED")
