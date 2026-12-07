#!/usr/bin/env python3
"""
eval.py - Evaluation script for MiniMind model.

Separate evaluation pipeline to verify model behavior after training.
"""

import os
import sys
import torch
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from model.LMConfig import LMConfig
from model.minimind import MiniMindModel, softmax


def main():
    parser_args = {
        "--data_dir": None,
        "--checkpoint": None,
        "--max_new_tokens": 50,
    }
    data_dir = parser_args["--data_dir"]
    checkpoint_path = parser_args["--checkpoint"]
    max_new_tokens = parser_args["--max_new_tokens"]

    # Load config from checkpoint if provided
    config = LMConfig()
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading config from {checkpoint_path}")
        import json
        with open(checkpoint_path, "r") as f:
            ckpt_cfg = json.load(f)
        config = LMConfig(
            dim=ckpt_cfg.get("dim", 64),
            n_head=ckpt_cfg.get("n_head", 8),
            n_layer=ckpt_cfg.get("n_layer", 6),
            vocab_size=ckpt_cfg.get("vocab_size", 50277),
            learning_rate=ckpt_cfg.get("learning_rate", 3e-4),
            batch_size=ckpt_cfg.get("batch_size", 256),
            max_steps=ckpt_cfg.get("max_steps", 5000),
        )

    # Initialize model
    model = MiniMindModel(config)

    # Load checkpoint weights if provided
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint weights from {checkpoint_path}")
        # In a full implementation, we'd load state_dict here
        # For now, just verify model is functional
        try:
            # Try to load as state dict format
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                model.load_state_dict(ckpt["state_dict"])
            else:
                model.load_state_dict(ckpt)
            print("Checkpoint loaded successfully")
        except Exception as e:
            print(f"Note: could not load checkpoint weights: {e}")
            print("Using randomly initialized model")

    # Evaluation: generate text from prompt
    model.eval()
    prompts = [
        "Once upon a time",
        "The meaning of life is",
        "In the year",
    ]

    print(f"
{'='*60}")
    print("Text generation evaluation")
    print(f"{'='*60}")

    for prompt in prompts:
        # Encode prompt simply (ord-based fallback)
        idx = torch.tensor([[ord(c) for c in prompt[:20]]], dtype=torch.long)
        generated = model.generate(idx, max_new_tokens=max_new_tokens)
        # Decode back (very rough)
        full_ids = generated[0].tolist()
        text = "".join(chr(i % 256) for i in full_ids[:len(prompt) + max_new_tokens])
        print(f"Prompt: '{prompt}'")
        print(f"Generated (first 80 chars): {text[:80]}")
        print()

    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model summary:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Config dim: {config.dim}, n_layer: {config.n_layer}")
    print(f"  vocab_size: {config.vocab_size}")
    print(f"  Expected ~64M params: {total_params / 1e6:.2f}M")

    # Quick forward pass test
    test_idx = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        logits = model.forward(test_idx)
    print(f"
Forward pass test:")
    print(f"  Input shape: {test_idx.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits dtype: {logits.dtype}")

    print("
Evaluation complete!")


if __name__ == "__main__":
    main()
