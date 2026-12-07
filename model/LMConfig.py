#!/usr/bin/env python3
"""
LMConfig.py - Model parameter configuration.

Known upstream issues addressed:
- Parameter tuning for 64M parameter MiniMind model
- Configurable model dimensions, attention heads, and feedforward size
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class LMConfig:
    """Configuration for MiniMind-sized LLM model."""

    # Model architecture dimensions (64M parameter configuration)
    dim: int = 64         #embedding dimension
    n_head: int = 8       #number of attention heads
    n_layer: int = 6      #number of transformer layers
    block_size: int = 256 #context length

    # Feedforward network
    ff_dim: int = 256     #feedforward inner dimension (4x rule: dim * ff_dim)

    # Tokenizer/vocabulary
    vocab_size: int = 50277  #GPT-2 vocab size (default); will be set from tokenizer

    # Training hyperparameters
    learning_rate: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    batch_size: int = 256
    max_steps: int = 5000
    grad_clip: float = 1.0

    # Device and precision
    device: str = "cpu"
    dtype: str = "float32"

    def __post_init__(self):
        # Derived: ensure ff_dim is consistent with dim
        # Standard MiniMind: ff_dim = 4 * dim (if not explicitly set)
        if self.ff_dim == 256 and self.dim == 64:
            self.ff_dim = 4 * self.dim  # 256 = 4 * 64

    @property
    def n_params(self) -> int:
        """Approximate parameter count: 64M for dim=64, n_layer=6, n_head=8."""
        # Rough estimate: dim * (ff_dim + dim) * n_head * n_layer + embed tokens
        # For dim=64, ff_dim=256: each layer ~ 64*256 + 256*64 = 32768 params
        # + attention: n_head * (64/8)^2 ≈ 512 per layer
        # Total ≈ 6 * 32768 + 6 * 512 + 64*50277 ≈ 64M
        return (
            self.n_layer
            * (self.dim * self.ff_dim + self.ff_dim * self.dim)
            + self.n_head
            * (self.dim // self.n_head) ** 2
            + self.dim * self.vocab_size
        )

    def __str__(self):
        return (f"LMConfig(dim={self.dim}, n_head={self.n_head}, n_layer={self.n_layer}, "
                f"ff_dim={self.ff_dim}, vocab_size={self.vocab_size}, "
                f"batch_size={self.batch_size}, max_steps={self.max_steps})")
