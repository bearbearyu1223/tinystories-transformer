#!/usr/bin/env python3
"""
Download and prepare TinyStories dataset with different configurations.

This script:
1. Downloads the TinyStories dataset from HuggingFace
2. Creates three data directories: data/, data_quicktest/, data_test/
3. Samples data appropriately for quick testing and development

Usage:
    python setup_data.py
    # Or if installed: setup-data
"""

import os
import urllib.request
from pathlib import Path

# Try to import tqdm, but make it optional
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


class DownloadProgressBar:
    """Progress bar for file downloads (with tqdm if available)."""
    def __init__(self, **kwargs):
        if HAS_TQDM:
            self.pbar = tqdm(unit='B', unit_scale=True, miniters=1, **kwargs)
        else:
            self.pbar = None
            print(f"Downloading {kwargs.get('desc', 'file')}...")

    def update_to(self, b=1, bsize=1, tsize=None):
        if self.pbar:
            if tsize is not None:
                self.pbar.total = tsize
            self.pbar.update(b * bsize - self.pbar.n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.pbar:
            self.pbar.close()


def download_file(url, output_path):
    """Download a file with progress bar."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with DownloadProgressBar(desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def sample_file(input_path, output_path, num_lines, seed=42):
    """
    Sample first num_lines from input file and write to output file.

    For deterministic sampling, we just take the first N lines which is fast
    and ensures consistent results across runs.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Sampling {num_lines:,} lines from {input_path.name}...")

    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        for i, line in enumerate(infile):
            if i >= num_lines:
                break
            outfile.write(line)

    print(f"  ✓ Created {output_path} ({num_lines:,} lines)")


def main():
    """Main entry point for dataset setup."""
    print("=" * 70)
    print("TinyStories Dataset Setup")
    print("=" * 70)
    print()

    # Dataset URLs from HuggingFace
    base_url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
    train_url = f"{base_url}/TinyStoriesV2-GPT4-train.txt"
    val_url = f"{base_url}/TinyStoriesV2-GPT4-valid.txt"

    # Define directories and configurations
    data_dir = Path("data")
    quicktest_dir = Path("data_quicktest")
    test_dir = Path("data_test")

    train_file = "TinyStoriesV2-GPT4-train.txt"
    val_file = "TinyStoriesV2-GPT4-valid.txt"

    # Configuration: (directory, train_lines, val_lines, description)
    configs = [
        (data_dir, None, None, "Full dataset (for production training)"),
        (quicktest_dir, 10_000, 1_000, "Quicktest (10K train, 1K val) - for sanity checks"),
        (test_dir, 50_000, 5_000, "Test (50K train, 5K val) - for development"),
    ]

    # Step 1: Download full dataset
    print("Step 1: Downloading full TinyStories dataset")
    print("-" * 70)

    full_train_path = data_dir / train_file
    full_val_path = data_dir / val_file

    if full_train_path.exists():
        print(f"✓ Training file already exists: {full_train_path}")
    else:
        print(f"Downloading training file (~2.1GB)...")
        download_file(train_url, full_train_path)
        print(f"✓ Downloaded: {full_train_path}")

    if full_val_path.exists():
        print(f"✓ Validation file already exists: {full_val_path}")
    else:
        print(f"Downloading validation file (~21MB)...")
        download_file(val_url, full_val_path)
        print(f"✓ Downloaded: {full_val_path}")

    print()

    # Step 2: Create sampled datasets
    print("Step 2: Creating sampled datasets")
    print("-" * 70)

    for i, (dir_path, train_lines, val_lines, description) in enumerate(configs):
        if i == 0:
            # Skip full dataset - already downloaded
            print(f"✓ {description}")
            print(f"  Location: {dir_path}/")
            print()
            continue

        print(f"{description}")
        print(f"  Location: {dir_path}/")

        # Sample training file
        if train_lines:
            train_suffix = dir_path.name.replace('data_', '-') if 'data_' in dir_path.name else ''
            output_train = dir_path / train_file.replace('.txt', f'{train_suffix}.txt')

            if output_train.exists():
                print(f"  ✓ Training file already exists: {output_train.name}")
            else:
                sample_file(full_train_path, output_train, train_lines)

        # Sample validation file
        if val_lines:
            val_suffix = dir_path.name.replace('data_', '-') if 'data_' in dir_path.name else ''
            output_val = dir_path / val_file.replace('.txt', f'{val_suffix}.txt')

            if output_val.exists():
                print(f"  ✓ Validation file already exists: {output_val.name}")
            else:
                sample_file(full_val_path, output_val, val_lines)

        print()

    # Step 3: Summary
    print("=" * 70)
    print("Setup Complete!")
    print("=" * 70)
    print()
    print("Created directories:")
    print(f"  • data/           - Full dataset (15.6M train lines, 204K val lines)")
    print(f"  • data_quicktest/ - Quicktest (10K train lines, 1K val lines)")
    print(f"  • data_test/      - Test (50K train lines, 5K val lines)")
    print()
    print("You can now run training with:")
    print(f"  • python train_transformer.py config_quicktest.json  # Quick sanity check")
    print(f"  • python train_transformer.py config_test.json       # Development")
    print(f"  • python train_transformer.py config_tinystories.json # Production")
    print()


if __name__ == '__main__':
    main()
