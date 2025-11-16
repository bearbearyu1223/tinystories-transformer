# TinyStories Transformer

A complete implementation of a Transformer language model trained on the TinyStories dataset, featuring BPE tokenization, multi-head attention with RoPE positional embeddings, and various text generation strategies.

## Overview

This project provides:
- **Training Pipeline**: Complete BPE tokenizer training and Transformer model training
- **Text Generation**: Multiple sampling strategies (greedy, temperature, top-k, top-p)
- **Cross-Platform GPU Support**: CUDA (NVIDIA), MPS (Apple Silicon), and CPU
- **CLI Tools**: Easy-to-use command-line interface for training and generation
- **Fast Testing**: Pre-configured sample datasets for quick iteration

## Model Architecture

- **Vocabulary Size**: 10,000 BPE tokens
- **Context Length**: 256 tokens
- **Model Dimension** (d_model): 512
- **Feed-Forward Dimension** (d_ff): 1,344 (≈ 8/3 × d_model)
- **Layers**: 4 transformer blocks
- **Attention Heads**: 16
- **Positional Encoding**: RoPE (Rotary Position Embedding) with θ=10,000
- **Total Parameters**: ~17M (non-embedding)

## Quick Start

### Installation

```bash
# Create virtual environment
uv venv

# Install all dependencies
uv sync

# Verify GPU detection
uv run check-device
```

### Download Dataset

Download and prepare the TinyStories dataset with all configurations:

```bash
# Download full dataset and create sampled versions
uv run setup-data
```

This will:
- Download the full TinyStories dataset (~2.1GB train, ~21MB validation)
- Create `data/` directory with the full dataset
- Create `data_quicktest/` with 10K train lines (for quick testing)
- Create `data_test/` with 50K train lines (for development)

**Note**: The full download takes a few minutes. If you already have the data, the script will skip existing files.

### Training a Model

```bash
# Quick test (10 iterations), take less than 1 min on Apple Macbook Pro M4 with 24GB Memory
uv run train-transformer --config config_quicktest.json

# Development (1,000 iterations), take less than 20 mins on Apple Macbook Pro M4 with 24GB Memory
uv run train-transformer --config config_test.json

# Full training (20,000 iterations), take ~7 hours on Apple Macbook Pro M4 with 24GB Memory
uv run train-transformer --config config_tinystories.json
```

### Generating Text

```bash
# Greedy decoding (deterministic)
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.0

# Creative generation
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9 \
    --max-tokens 150
```

## Installation

### Requirements

- Python 3.11+
- PyTorch 2.6.0 (2.2.2 for Intel Macs)
- 8GB+ RAM (24GB+ recommended for full training)
- GPU recommended but not required

### Using uv (Recommended)

This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable dependency management:

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv

# Install dependencies
uv sync
```

Then use either:

**Option 1**: Run with `uv run` (no activation needed)
```bash
uv run train-transformer --config config_test.json
uv run generate-text --checkpoint checkpoints/checkpoint_final.pt --prompt "Hello"
```

**Option 2**: Activate environment and use Python directly
```bash
source .venv/bin/activate  # macOS/Linux
python train_transformer.py --config config_test.json
```

### Using pip

```bash
pip install -e .
```

## Training

### Hardware Recommendations

| Hardware | Batch Size | Training Time (20K iters) | Notes |
|----------|------------|---------------------------|-------|
| **M4 MacBook Pro (24GB)** | 32 | ~8-12 hours | Use MPS GPU acceleration |
| **NVIDIA RTX 3090 (24GB)** | 64 | ~4-6 hours | Excellent performance |
| **NVIDIA RTX 4090 (24GB)** | 64 | ~3-5 hours | Best performance |
| **CPU Only** | 16 | 2-3 days | Not recommended |

### Configuration Files

Three pre-configured files are provided, each with optimized sample datasets for fast iteration:

1. **config_quicktest.json** - Ultra-fast sanity check
   - **Iterations**: 10 (< 1 minute on M4 MacBook Pro)
   - **Vocab size**: 2,000 tokens
   - **Dataset**: `data_quicktest/` (10K train lines, 1K val lines)
   - **Log file**: `logs/quicktest_training.log`
   - **Use case**: Quick code testing and debugging
   ```bash
   uv run train-transformer --config config_quicktest.json
   ```

2. **config_test.json** - Development testing
   - **Iterations**: 1,000 (< 20 minutes on M4 MacBook Pro)
   - **Vocab size**: 5,000 tokens
   - **Dataset**: `data_test/` (50K train lines, 5K val lines)
   - **Log file**: `logs/test_training.log`
   - **Use case**: Feature development and validation
   ```bash
   uv run train-transformer --config config_test.json
   ```

3. **config_tinystories.json** - Full production training
   - **Iterations**: 20,000 (~7 hours on M4 MacBook Pro)
   - **Vocab size**: 10,000 tokens
   - **Dataset**: `data/` (Full TinyStories dataset: 2.1GB train, 21MB val)
   - **Log file**: `logs/tinystories_training.log`
   - **Use case**: Final model training
   ```bash
   uv run train-transformer --config config_tinystories.json
   ```

**Note**: The quicktest and test configs use pre-sampled smaller datasets to avoid the slow tokenization of the full 2.1GB dataset. After first run, tokenized data is cached as `.npy` files for instant loading.

### Command-Line Options

```bash
uv run train-transformer \
    --config config_tinystories.json \
    --log-level INFO \
    --log-file logs/training.log \
    --checkpoint-dir checkpoints \
    --resume checkpoints/checkpoint_iter_5000.pt  # Resume from checkpoint
```

### Training Output

The training script will:
1. Download TinyStories dataset (if not present)
2. Train BPE tokenizer and save to config-specific directory (e.g., `tokenizer_quicktest/`)
3. Tokenize datasets and cache as `.npy` files (e.g., `data_quicktest/train_tokens.npy`)
4. Train model with progress bars and logging
5. Save checkpoints to config-specific directory (e.g., `checkpoints_quicktest/`)
6. Save training logs to config-specific log file (e.g., `logs/quicktest_training.log`)
7. Display training/validation loss

**Example output:**
```
Using device: mps
✓ Apple Silicon GPU detected (MPS)
  Unified Memory: Available for GPU acceleration

Training BPE Tokenizer...
  Vocabulary size: 10000
  ✓ Tokenizer saved to tokenizer/

Training model...
Epoch 1/1: 100%|████████| 20000/20000 [2:15:30<00:00]
  Step 10000 | Train Loss: 2.156 | Val Loss: 2.234
  ✓ Checkpoint saved: checkpoints/checkpoint_iter_10000.pt

Training complete! Final checkpoint: checkpoints/checkpoint_final.pt
```

## Text Generation

### Basic Usage

The `generate-text` command supports multiple sampling strategies:

#### Greedy Decoding (Deterministic)
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.0
```

#### Temperature Sampling
```bash
# More conservative (coherent)
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.7

# More creative (varied)
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 1.2
```

#### Top-k Sampling
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --top-k 50 \
    --temperature 0.8
```

#### Top-p (Nucleus) Sampling
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --top-p 0.9 \
    --temperature 0.8
```

#### Multiple Samples
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --num-samples 5 \
    --temperature 0.9
```

### Recommended Settings

**For coherent, high-quality stories:**
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9 \
    --max-tokens 150
```

**For creative, diverse outputs:**
```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 1.2 \
    --top-k 100 \
    --max-tokens 200 \
    --num-samples 5
```

See [GENERATION_GUIDE.md](GENERATION_GUIDE.md) for detailed generation documentation and troubleshooting.

### Programmatic API

You can also use the `TextGenerator` class in your own code:

```python
from generate_text import TextGenerator

# Initialize generator
generator = TextGenerator(
    checkpoint_path="checkpoints/checkpoint_final.pt",
    tokenizer_dir="tokenizer"
)

# Generate text
text = generator.generate(
    prompt="Once upon a time",
    max_tokens=100,
    temperature=0.8,
    top_k=50,
    top_p=0.9
)
print(text)

# Generate multiple samples
samples = generator.generate_multiple(
    prompt="Once upon a time",
    num_samples=5,
    temperature=0.9
)
```

## Project Structure

```
tinystories-transformer/
├── cs336_basics/           # Core implementation
│   ├── transformer_lm.py   # Transformer language model
│   ├── transformer_block.py    # Transformer block
│   ├── multihead_attention.py  # Multi-head attention
│   ├── attention.py        # Scaled dot-product attention
│   ├── rope.py             # RoPE positional embeddings
│   ├── embedding.py        # Token embeddings
│   ├── linear.py           # Linear layer
│   ├── rmsnorm.py          # RMS normalization
│   ├── swiglu.py           # SwiGLU activation
│   ├── bpe.py              # BPE tokenizer training
│   ├── tokenizer.py        # Tokenizer wrapper
│   └── training_utility.py # Training utilities (softmax, etc.)
├── train_transformer.py    # Training script
├── generate_text.py        # Text generation script
├── check_device.py         # GPU detection utility
├── setup_data.py           # Dataset download and setup script
├── visualize_training.py   # Training visualization generator
├── config_quicktest.json   # Ultra-fast test config
├── config_test.json        # Development test config
├── config_tinystories.json # Full training config
├── pyproject.toml          # Package configuration
├── data/                   # Full TinyStories dataset (2.1GB)
│   ├── TinyStoriesV2-GPT4-train.txt
│   ├── TinyStoriesV2-GPT4-valid.txt
│   ├── train_tokens.npy    # Cached tokenized data
│   └── val_tokens.npy
├── data_quicktest/         # Sample dataset for quick testing (1.4MB)
│   ├── TinyStoriesV2-GPT4-train-quicktest.txt
│   ├── TinyStoriesV2-GPT4-valid-quicktest.txt
│   ├── train_tokens.npy    # Cached tokenized data
│   └── val_tokens.npy
├── data_test/              # Sample dataset for development (6.8MB)
│   ├── TinyStoriesV2-GPT4-train-test.txt
│   ├── TinyStoriesV2-GPT4-valid-test.txt
│   ├── train_tokens.npy    # Cached tokenized data
│   └── val_tokens.npy
├── tokenizer/              # Full training tokenizer (10K vocab)
├── tokenizer_quicktest/    # Quick test tokenizer (2K vocab)
├── tokenizer_test/         # Dev test tokenizer (5K vocab)
├── checkpoints/            # Full training checkpoints
├── checkpoints_quicktest/  # Quick test checkpoints
├── checkpoints_test/       # Dev test checkpoints
├── logs/                   # Training logs (timestamped)
│   ├── quicktest_training_YYYYMMDD_HHMMSS.log
│   ├── test_training_YYYYMMDD_HHMMSS.log
│   └── tinystories_training_YYYYMMDD_HHMMSS.log
├── training_comparison.png         # Cross-config training comparison
├── quicktest_training_progress.png # Quicktest detailed metrics
├── test_training_progress.png      # Test detailed metrics
├── tinystories_training_progress.png # Full training detailed metrics
├── GENERATION_GUIDE.md     # Detailed generation guide
├── TRAINING_ANALYSIS.md    # Comprehensive training analysis
└── README.md               # This file
```

## Troubleshooting

### GPU Not Detected

**Problem**: `⚠️ CPU will be used (training will be slow)`

**Solutions**:
- **macOS**: Ensure you have macOS 12.3+ and PyTorch with MPS support
- **Linux/Windows**: Install CUDA-compatible PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- **Verify**: Run `uv run check-device` to diagnose

### Out of Memory

**Problem**: `RuntimeError: CUDA out of memory` or similar

**Solutions**:
```bash
# Reduce batch size in config file
"batch_size": 16,  # Try 16, 8, or even 4

# Or use CPU (slower but works)
# Training will automatically fall back to CPU if no GPU detected
```

### Slow Tokenization

**Problem**: Initial tokenization takes a long time

**Solutions**:
- Use `config_quicktest.json` or `config_test.json` which use pre-sampled smaller datasets
- After first run, tokenized data is cached as `.npy` files for instant loading
- For custom datasets, consider creating your own sample files similar to `data_quicktest/`

### Repetitive Generation Output

**Problem**: Model keeps repeating the same phrases

**Solutions**:
```bash
# Increase temperature
--temperature 1.0

# Add top-k filtering
--top-k 40

# Add nucleus sampling
--top-p 0.9

# Or use a later checkpoint (model may need more training)
```

## CLI Reference

### train-transformer

```
train-transformer --config PATH [OPTIONS]

Required:
  --config PATH              Path to JSON configuration file

Optional:
  --log-level LEVEL         Logging level: DEBUG/INFO/WARNING/ERROR (default: INFO)
  --log-file PATH           Save logs to file
  --checkpoint-dir DIR      Checkpoint directory (default: checkpoints)
  --resume PATH             Resume from checkpoint
```

### generate-text

```
generate-text --checkpoint PATH --prompt TEXT [OPTIONS]

Required:
  --checkpoint PATH         Path to model checkpoint (.pt file)
  --prompt TEXT            Input text prompt

Optional:
  --tokenizer-dir DIR      Tokenizer directory (default: tokenizer)
  --max-tokens INT         Max tokens to generate (default: 100)
  --temperature FLOAT      Sampling temperature (default: 1.0, 0.0=greedy)
  --top-k INT             Top-k filtering (default: None)
  --top-p FLOAT           Top-p/nucleus filtering (default: None)
  --num-samples INT       Number of samples (default: 1)
  --device STR            Device: cuda/mps/cpu (default: auto)
  --stop-token STR        Stop at this token (default: None)
```

### check-device

```
check-device

No arguments required. Displays system and GPU information.
```

## Contributing

This project was developed as part of CS336: Language Modeling from Scratch at Stanford University.

## License

MIT License - see LICENSE file for details

## Acknowledgments

- **TinyStories Dataset**: Eldan, R., & Li, Y. (2023). "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"
- **Transformer Architecture**: Vaswani et al. (2017). "Attention Is All You Need"
- **RoPE**: Su et al. (2021). "RoFormer: Enhanced Transformer with Rotary Position Embedding"

## Additional Resources

- [GENERATION_GUIDE.md](GENERATION_GUIDE.md) - Comprehensive text generation guide
- [CS336 Course Website](https://stanford-cs336.github.io/spring2025/)
