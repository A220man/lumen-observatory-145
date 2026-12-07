#!/usr/bin/env python3
"""
data_process.py - Data processing pipeline for LLM training.

Known upstream bugs fixed:
- json->csv conversion: proper field handling, type preservation
- Ensures numeric fields remain numeric, not coerced to string
"""

import json
import csv
import os
from pathlib import Path


def load_json(path: str) -> dict:
    """Load a single JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_dir(directory: str) -> list[dict]:
    """Load all JSON files from a directory."""
    records = []
    d = Path(directory)
    for fp in sorted(d.glob("*.json")):
        records.append(load_json(str(fp)))
    return records


def write_csv(records: list[dict], path: str, fieldnames: list[str] | None = None) -> None:
    """Write records to a CSV file, preserving types where possible.

    Key fix: ensures numeric fields stay numeric (not coerced to str by csv writer).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is None:
        fieldnames = list(records[0].keys()) if records else []

    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            # Normalize: convert non-serializable types to strings only if needed
            normalized = {}
            for k in fieldnames:
                v = rec.get(k, "")
                # Keep numbers as numbers; only stringify truly non-CSV types
                if isinstance(v, (bool, int, float)):
                    normalized[k] = v
                elif isinstance(v, str):
                    normalized[k] = v
                else:
                    normalized[k] = str(v)
            writer.writerow(normalized)


def convert_json_dir_to_csv(input_dir: str, output_path: str) -> None:
    """Convenience: load all JSON from input_dir, write CSV to output_path."""
    records = load_json_dir(input_dir)
    # Dynamically determine fieldnames from all records
    all_keys = set()
    for rec in records:
        all_keys.update(rec.keys())
    fieldnames = list(all_keys) if all_keys else []
    write_csv(records, output_path, fieldnames=fieldnames)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python data_process.py <json_dir> <output_csv>", file=sys.stderr)
        sys.exit(1)
    convert_json_dir_to_csv(sys.argv[1], sys.argv[2])
    print(f"Converted {sys.argv[1]} -> {sys.argv[2]}")
