#!/usr/bin/env python3
"""
eval.py - Evaluation script for MiniMind model.

Separate evaluation pipeline to verify model behavior after training.
"""

import os
import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from model.LMConfig import LMConfig
from model.minimind import MiniMindModel, softmax


def main():
    config = LMConfig(dim=64, n_head=8, n_layer=6, vocab_size=50277)
    model = MiniMindModel(config)

    # Evaluation: generate text from prompt
    # Model has no dropout/train-eval state
    prompts = [
        "Hello",
        "Once upon a time",
        "The meaning of life is",
        "In the year",
    ]

    print("\n" + "="*60)
    print("Text generation evaluation")
    print("="*60)

    for prompt in prompts:
        # Encode prompt simply (ord-based fallback)
        idx = torch.tensor([[ord(c) for c in prompt[:20]]], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(idx, max_new_tokens=20)
        # Decode back (very rough - just show first few chars, handle NaN)
        gen_arr = generated[0]
        gen_text_parts = []
        for x in gen_arr[:30]:
            v = int(x)
            if 32 <= v < 127:
                gen_text_parts.append(chr(v))
            else:
                gen_text_parts.append('?')
        gen_text = ''.join(gen_text_parts)
        print("Prompt: %s" % prompt)
        print("Generated: %s" % gen_text)

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    print("\nModel summary:")
    print("  Total parameters: %d" % total_params)
    print("  Config dim: %d, n_layer: %d" % (config.dim, config.n_layer))
    print("  vocab_size: %d" % config.vocab_size)
    print("  Expected ~64M params: %.2fM" % (total_params / 1e6,))

    # Quick forward pass test
    test_idx = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        logits = model.forward(test_idx)
    print("\nForward pass test:")
    print("  Input shape: %s" % str(test_idx.shape))
    print("  Logits shape: %s" % str(logits.shape))
    print("  Logits dtype: %s" % str(logits.dtype))

    # Check for NaN in logits
    has_nan = np.any(np.isnan(logits))
    print("  Logits contains NaN: %s" % has_nan)

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
