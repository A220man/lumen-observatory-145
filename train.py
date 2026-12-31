#!/usr/bin/env python3
"""
train.py - Training script for MiniMind model.

End-to-end training pipeline with data processing, model, and evaluation.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add repo to path
sys.path.insert(0, os.path.dirname(__file__))

from data.data_process import convert_json_dir_to_csv, load_json_dir
from model.LMConfig import LMConfig
from model.minimind import MiniMindModel, softmax
from dataset import SFTDataset, create_dataloader


def parse_args():
    parser = argparse.ArgumentParser(description="MiniMind SFT Training")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory containing training JSON files")
    parser.add_argument("--train_csv", type=str, default=None,
                        help="Pre-converted CSV training data")
    parser.add_argument("--val_csv", type=str, default=None,
                        help="Pre-converted CSV validation data")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--max_steps", type=int, default=5000,
                        help="Max training steps")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for checkpoints")
    parser.add_argument("--tokenizer_name", type=str, default="none",
                        help="Tokenizer name or path")
    return parser.parse_args()


def main():
    args = parse_args()
    # Initialize model
    config = LMConfig(dim=64, n_head=8, n_layer=6, vocab_size=50277)
    model = MiniMindModel(config)

    # Load data
    data_dir = args.data_dir or "./dataset"
    train_csv = args.train_csv or "./dataset/train.csv"
    val_csv = args.val_csv or "./dataset/val.csv"

    train_loader = create_dataloader(train_csv, batch_size=config.batch_size)
    val_loader = create_dataloader(val_csv, batch_size=config.batch_size)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    print("\nStarting training: %d epochs, %d batches/epoch" % (args.epochs, len(train_loader)))
    print("Model parameters: %d" % (sum(p.numel() for p in model.parameters()),))

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"]  # (B, T)
            labels = batch["labels"]
            attention_mask = batch["attention_mask"]

            optimizer.zero_grad()
            logits = model.forward(input_ids)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.long().reshape(-1))
            loss.backward()
            torch.nn.clip_grad_value_(model.parameters(), config.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        print("Epoch %d/%d, avg loss: %.4f" % (epoch+1, args.epochs, avg_loss))

    # Save checkpoint
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, "model.pth")
    torch.save(model.state_dict(), ckpt_path)
    print("Training complete! Checkpoint saved to %s" % ckpt_path)


if __name__ == "__main__":
    main()
