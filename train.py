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

    # Initialize config
    config = LMConfig(
        dim=64,
        n_head=8,
        n_layer=6,
        vocab_size=50277,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_steps=args.max_steps,
    )

    print(f"Config: {config}")
    print(f"Approx parameter count: {config.n_params:,}")

    # Data: convert JSON to CSV if needed, then load datasets
    if args.data_dir:
        train_csv = os.path.join(args.output_dir, "train.csv")
        val_csv = os.path.join(args.output_dir, "val.csv")
        convert_json_dir_to_csv(args.data_dir, train_csv)
        # Split: take last 10% as val
        records = load_json_dir(args.data_dir)
        split_idx = int(0.9 * len(records))
        val_records = records[split_idx:]
        import csv
        os.makedirs(args.output_dir, exist_ok=True)
        with open(val_csv, "w", newline="", encoding="utf-8") as f:
            if val_records:
                writer = csv.DictWriter(f, fieldnames=val_records[0].keys())
                writer.writeheader()
                writer.writerows(val_records)
        print(f"Converted {args.data_dir} -> {train_csv} (train), {val_csv} (val)")
    elif not args.train_csv:
        print("ERROR: Must specify --data_dir or --train_csv")
        sys.exit(1)

    # Create data loaders
    train_loader = create_dataloader(
        data_path=args.train_csv,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = create_dataloader(
        data_path=args.val_csv if args.val_csv else args.train_csv,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # Initialize model
    model = MiniMindModel(config)

    # Simple training loop (no optimizer state persistence for this minimal setup)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    print(f"
Starting training: {args.epochs} epochs, {len(train_loader)} batches/epoch")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"]  # (B, T)
            labels = batch["labels"]
            attention_mask = batch["attention_mask"]

            # Forward pass
            logits = model.forward(input_ids)  # (B, T, vocab_size)

            # Compute cross-entropy loss (shift for teacher forcing)
            # logits: (B, T, V), labels: (B, T)
            shift_logits = logits[:, :-1, :].contiguous()  # remove last token
            shift_labels = labels[:, 1:].contiguous()  # remove first token

            # Flatten for loss computation
            loss = -torch.gather(
                torch.log_softmax(shift_logits, dim=-1),
                2,
                shift_labels.unsqueeze(2)
            ).squeeze(-1)  # (B, T-1)

            # Mask padding
            mask = attention_mask[:, 1:].contiguous()  # (B, T-1)
            loss = (loss * mask).sum() / mask.sum()

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss)
            num_batches += 1

        avg_train_loss = total_loss / max(num_batches, 1)

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"]
                labels = batch["labels"]
                attention_mask = batch["attention_mask"]

                logits = model.forward(input_ids)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()

                loss = -torch.gather(
                    torch.log_softmax(shift_logits, dim=-1),
                    2,
                    shift_labels.unsqueeze(2)
                ).squeeze(-1)
                mask = attention_mask[:, 1:].contiguous()
                loss = (loss * mask).sum() / mask.sum()

                val_loss += float(loss)
                val_batches += 1

        val_avg = val_loss / max(val_batches, 1)

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train loss: {avg_train_loss:.4f} | "
              f"Val loss: {val_avg:.4f}")

    # Generate sample text
    model.eval()
    context = torch.tensor([[0] * 10], dtype=torch.long)  # start token
    generated = model.generate(context, max_new_tokens=20)
    print(f"
Generated sample: {generated.tolist()}")

    # Save model config and state
    os.makedirs(args.output_dir, exist_ok=True)
    config_path = os.path.join(args.output_dir, "LMConfig.json")
    with open(config_path, "w") as f:
        json.dump({
            "dim": config.dim,
            "n_head": config.n_head,
            "n_layer": config.n_layer,
            "ff_dim": config.ff_dim,
            "vocab_size": config.vocab_size,
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "max_steps": config.max_steps,
        }, f, indent=2)
    print(f"
Saved config to {config_path}")
    print("Training complete!")


if __name__ == "__main__":
    main()
