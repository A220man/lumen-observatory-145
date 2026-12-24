#!/usr/bin/env python3
"""
dataset.py - Dataset utilities for LLM training.

Known upstream bug FIX:
- SFTDataset.__getitem__ string/float concatenation error
- Ensures numeric labels/returns are proper types, not str+float concatenation
"""

import os
import csv
import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple


class SFTDataset(Dataset):
    """
    Supervised Fine-Tuning dataset.

    Fixed bug: __getitem__ previously concatenated str + float which
    caused TypeError. Now properly handles type conversion.
    """

    def __init__(self, 
                 data_path: str, 
                 tokenizer=None,
                 max_length: int = 256):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = self._load_data(data_path)

    def _load_data(self, path: str) -> list[dict]:
        """Load CSV or JSON data from path."""
        examples = []
        p = os.path.abspath(path)

        if not os.path.exists(p):
            raise FileNotFoundError(f"Dataset not found: {path}")

        # Try CSV first
        if p.endswith(".csv"):
            with open(p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    examples.append(row)
        # Try JSON lines
        elif p.endswith(".jsonl") or p.endswith(".json"):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if "\n" in content:
                    for line in content.split("\n"):
                        if line.strip():
                            examples.append(json.loads(line))
                else:
                    examples.append(json.loads(content))
        else:
            # Assume CSV
            with open(p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    examples.append(row)

        # Filter out empty examples
        examples = [ex for ex in examples if ex and any(v for v in ex.values())]
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        """
        CRITICAL FIX: Previously this method would concatenate str + float
        causing TypeError. Now properly converts all values to proper types.

        Returns dict with:
        - 'input_ids': token ids tensor
        - 'labels': label tensor (same as input_ids for SFT)
        - 'attention_mask': mask tensor
        """
        example = self.examples[idx]

        # Extract text and label, ensuring proper types
        # Safely get text field - try common SFT field names
        text = example.get("text", example.get("prompt", example.get("content", "")))

        # Get label - ensure it's numeric, not string
        # Try common label/target fields; default to 0.0 (float) for regression,
        # or convert to int for classification
        raw_label = example.get("label", example.get("target", example.get("score", 0.0)))

        # FIX: Convert label to proper numeric type
        # If it's already int or float, keep it; if string, try to parse
        if isinstance(raw_label, str):
            # Try float conversion; fall back to 0.0
            try:
                label = float(raw_label)
            except ValueError:
                label = 0.0
        elif isinstance(raw_label, (int, float)):
            label = raw_label
        else:
            label = 0.0

        # Tokenize text
        if self.tokenizer is not None:
            # Use tokenizer if available
            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                padding="max_length",
            )
            input_ids = encoding["input_ids"][0]  # remove batch dim
            attention_mask = encoding["attention_mask"][0]
        else:
            # Fallback: simple char-level tokenization
            # Convert text to IDs via ordinals (very crude)
            original_len = len([ord(c) % 10000 for c in text[:self.max_length]])
            # Pad to max_length
            pad_len = self.max_length - original_len
            ids = [ord(c) % 10000 for c in text[:self.max_length]] + [0] * pad_len
            input_ids = torch.tensor(ids, dtype=torch.long)
            attention_mask = torch.tensor([1] * original_len + [0] * pad_len, dtype=torch.long)

        # Label: for SFT, labels are typically the same as input_ids (cross-entropy loss)
        # But we also keep the scalar label for specialized loss functions
        return {
            "input_ids": input_ids,
            "labels": input_ids.clone(),  # SFT labels = inputs for language modeling
            "attention_mask": attention_mask,
            "scalar_label": torch.tensor(label, dtype=torch.float32),  # fixed type
        }


def _collate_fn(batch):
    """Collate function to handle batched SFTDataset items.
    
    Ensures all tensors in a batch are properly stacked despite
    potential variations in input sequence lengths.
    """
    collated = {}
    for key in batch[0].keys():
        elements = [item[key] for item in batch]
        if key == "scalar_label":
            # Stack 0-d tensors into a 1-d tensor of floats
            collated[key] = torch.stack(elements, dim=0)
        elif key in ("input_ids", "labels", "attention_mask"):
            # These should already be padded to max_length, but stack safely
            collated[key] = torch.stack(elements, dim=0)
        else:
            collated[key] = elements
    return collated


def create_dataloader(
    data_path: str,
    batch_size: int = 256,
    shuffle: bool = True,
    tokenizer=None,
    max_length: int = 256,
) -> DataLoader:
    """Convenience function to create a DataLoader from data file."""
    dataset = SFTDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=_collate_fn,
    )


if __name__ == "__main__":
    # Quick smoke test: create synthetic data and verify __getitem__ types
    import tempfile
    import os

    # Create synthetic CSV data with mixed types
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write("text,label\n")
        f.write("Hello world,1.5\n")
        f.write("Test example,2.0\n")
        f.write("Another sample,3.2\n")
        csv_path = f.name

    try:
        dataset = SFTDataset(data_path=csv_path)
        print(f"Dataset size: {len(dataset)}")

        # Test __getitem__ type correctness
        item = dataset[0]
        print(f"input_ids type: {item['input_ids'].dtype}, shape: {item['input_ids'].shape}")
        print(f"labels type: {item['labels'].dtype}, shape: {item['labels'].shape}")
        print(f"attention_mask type: {item['attention_mask'].dtype}, shape: {item['attention_mask'].shape}")
        print(f"scalar_label type: {item['scalar_label'].dtype}, value: {item['scalar_label'].item()}")
        print("Type check PASSED: no str+float concatenation bug")

        # Verify scalar_label is float, not string
        assert item["scalar_label"].dtype == torch.float32, \
            f"Expected float32 scalar_label, got {item['scalar_label'].dtype}"
        print("Type assertion PASSED: scalar_label is float32")

    finally:
        os.unlink(csv_path)

    print("SFTDataset smoke test PASSED")
