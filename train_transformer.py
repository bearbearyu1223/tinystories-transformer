#!/usr/bin/env python3
"""
Training script for Transformer language model on TinyStories dataset.

This script provides a complete pipeline for:
1. Training/loading a BPE tokenizer
2. Tokenizing datasets
3. Training a Transformer language model
4. Evaluating and checkpointing
5. Generating sample text

Features:
- Configurable logging levels (DEBUG, INFO, WARNING, ERROR)
- Progress tracking with tqdm
- Comprehensive error handling
- Command-line configuration
- Resume from checkpoints
- WandB integration (optional)
- GPU acceleration (CUDA for NVIDIA, MPS for Apple Silicon)

Usage:
    uv run train_transformer.py --config config.json
    uv run train_transformer.py --log-level DEBUG --max-iters 10000
    uv run train_transformer.py --help

Examples:
    # Quick sanity check (10 iterations)
    uv run train_transformer.py --config config_quicktest.json

    # Test run (1000 iterations)
    uv run train_transformer.py --config config_test.json

    # Full training with custom batch size
    uv run train_transformer.py --config config_tinystories.json --batch-size 32
"""

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import traceback

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from cs336_basics.bpe import train_bpe_tokenizer, save_tokenizer, load_tokenizer
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.training_utility import (
    AdamW,
    get_batch,
    get_lr_cosine_schedule,
    gradient_clipping,
    save_checkpoint,
    load_checkpoint,
    cross_entropy,
)


@dataclass
class TrainingConfig:
    """Configuration for transformer training.

    Attributes:
        # Data paths
        data_dir: Directory containing training data
        train_file: Training text file name
        val_file: Validation text file name

        # Tokenizer configuration
        vocab_size: Size of vocabulary for BPE tokenizer
        special_tokens: List of special tokens

        # Model configuration
        context_length: Maximum sequence length
        d_model: Model dimension
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        d_ff: Feed-forward dimension
        rope_theta: RoPE theta parameter

        # Training configuration
        batch_size: Training batch size
        max_iters: Maximum training iterations
        learning_rate: Peak learning rate
        min_lr: Minimum learning rate for cosine schedule
        warmup_iters: Number of warmup iterations
        weight_decay: AdamW weight decay
        grad_clip: Gradient clipping threshold (0 = no clipping)
        beta1: Adam beta1 parameter
        beta2: Adam beta2 parameter

        # Logging and checkpointing
        eval_interval: Evaluate every N iterations
        log_interval: Log training metrics every N iterations
        eval_iters: Number of batches for evaluation
        checkpoint_interval: Save checkpoint every N iterations

        # Paths for outputs
        tokenizer_dir: Directory to save tokenizer
        checkpoint_dir: Directory to save checkpoints

        # Optional
        seed: Random seed for reproducibility
        use_wandb: Whether to use Weights & Biases logging
        wandb_project: WandB project name
        wandb_run_name: WandB run name
        resume_from: Path to checkpoint to resume from
        log_file: Path to save training logs (None = console only)
    """
    # Data paths
    data_dir: str = "data"
    train_file: str = "TinyStoriesV2-GPT4-train.txt"
    val_file: str = "TinyStoriesV2-GPT4-valid.txt"

    # Tokenizer configuration
    vocab_size: int = 10000
    special_tokens: list = None

    # Model configuration
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000.0

    # Training configuration
    batch_size: int = 64
    max_iters: int = 20000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 1000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # Logging and checkpointing
    eval_interval: int = 500
    log_interval: int = 100
    eval_iters: int = 200
    checkpoint_interval: int = 2000

    # Paths for outputs
    tokenizer_dir: str = "tokenizer"
    checkpoint_dir: str = "checkpoints"

    # Optional
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "transformer-tinystories"
    wandb_run_name: Optional[str] = None
    resume_from: Optional[str] = None
    log_file: Optional[str] = None

    def __post_init__(self):
        """Set default values for mutable fields."""
        if self.special_tokens is None:
            self.special_tokens = ["<|endoftext|>"]

    @classmethod
    def from_json(cls, json_path: str) -> 'TrainingConfig':
        """Load configuration from JSON file.

        Args:
            json_path: Path to JSON configuration file

        Returns:
            TrainingConfig instance
        """
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)

    def to_json(self, json_path: str):
        """Save configuration to JSON file.

        Args:
            json_path: Path to save JSON configuration
        """
        with open(json_path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    def validate(self) -> Tuple[bool, Optional[str]]:
        """Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_message)
        """
        if self.vocab_size <= 256:
            return False, "vocab_size must be > 256 (for byte tokens)"

        if self.context_length <= 0:
            return False, "context_length must be positive"

        if self.d_model % self.num_heads != 0:
            return False, f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"

        if self.batch_size <= 0:
            return False, "batch_size must be positive"

        if self.learning_rate <= 0 or self.min_lr <= 0:
            return False, "learning rates must be positive"

        if self.min_lr >= self.learning_rate:
            return False, "min_lr must be less than learning_rate"

        return True, None


class TransformerTrainer:
    """Trainer class for Transformer language model.

    This class handles the complete training pipeline including:
    - Tokenizer training/loading
    - Dataset tokenization
    - Model initialization
    - Training loop with evaluation and checkpointing
    - Sample generation
    - GPU acceleration (CUDA for NVIDIA, MPS for Apple Silicon)

    Attributes:
        config: Training configuration
        logger: Python logger instance
        device: torch device (cuda/mps/cpu)
        tokenizer: BPE tokenizer instance
        model: Transformer model instance
        optimizer: AdamW optimizer instance
        train_data: Memory-mapped training data
        val_data: Memory-mapped validation data
    """

    def __init__(self, config: TrainingConfig, log_level: str = "INFO"):
        """Initialize the trainer.

        Args:
            config: Training configuration
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.config = config
        self.actual_log_file: Optional[str] = None  # Will be set by _setup_logging
        self.logger = self._setup_logging(log_level, config.log_file)
        self.device = self._get_device()

        # Initialize later
        self.tokenizer: Optional[Tokenizer] = None
        self.model: Optional[TransformerLM] = None
        self.optimizer: Optional[AdamW] = None
        self.train_data: Optional[np.ndarray] = None
        self.val_data: Optional[np.ndarray] = None

        # Training state
        self.start_iter = 0
        self.train_losses = []
        self.val_losses = []
        self.iterations = []

        self.logger.info("=" * 80)
        self.logger.info("TRANSFORMER TRAINER INITIALIZED")
        self.logger.info("=" * 80)

        # Log system information
        self.logger.info(f"System: {platform.system()} {platform.release()}")
        self.logger.info(f"Platform: {platform.platform()}")
        self.logger.info(f"Processor: {platform.processor() or platform.machine()}")
        self.logger.info(f"Python: {platform.python_version()}")
        self.logger.info(f"PyTorch: {torch.__version__}")

        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Logging level: {log_level}")
        if self.actual_log_file:
            self.logger.info(f"Logging to file: {self.actual_log_file}")

    def _setup_logging(self, log_level: str, log_file: Optional[str] = None) -> logging.Logger:
        """Setup logging configuration.

        Args:
            log_level: Logging level string
            log_file: Optional path to log file (None = console only)

        Returns:
            Configured logger instance
        """
        logger = logging.getLogger("TransformerTrainer")
        logger.setLevel(getattr(logging, log_level.upper()))

        # Clear existing handlers
        logger.handlers.clear()

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler (if log_file specified)
        if log_file:
            # Create log directory if needed
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            # Add timestamp to log filename to create unique log per run
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            stem = log_path.stem  # filename without extension
            suffix = log_path.suffix  # .log
            timestamped_filename = f"{stem}_{timestamp}{suffix}"
            timestamped_log_path = log_path.parent / timestamped_filename

            file_handler = logging.FileHandler(timestamped_log_path, mode='w')
            file_handler.setLevel(getattr(logging, log_level.upper()))
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            # Store the actual log file path for user reference
            self.actual_log_file = str(timestamped_log_path)

        logger.propagate = False

        return logger

    def _get_device(self) -> torch.device:
        """Get the device for training.

        Detects and selects the best available device:
        1. CUDA (NVIDIA GPUs on Linux/Windows)
        2. MPS (Apple Silicon on macOS)
        3. CPU (fallback)

        Returns:
            torch device (cuda, mps, or cpu)
        """
        self.logger.debug("Detecting available compute devices...")

        # Check for CUDA (NVIDIA GPUs on Linux/Windows)
        if torch.cuda.is_available():
            device = torch.device('cuda')
            self.logger.info(f"✓ CUDA GPU detected: {torch.cuda.get_device_name(0)}")
            memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            self.logger.info(f"  GPU Memory: {memory_gb:.2f} GB")
            self.logger.debug(f"  CUDA Version: {torch.version.cuda}")

        # Check for MPS (Apple Silicon on macOS)
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
            self.logger.info(f"✓ Apple Silicon GPU detected (MPS)")
            self.logger.info(f"  Unified Memory: Available for GPU acceleration")
            if platform.system() == 'Darwin':
                self.logger.debug(f"  macOS Version: {platform.mac_ver()[0]}")

        # Fallback to CPU
        else:
            device = torch.device('cpu')
            self.logger.warning("⚠ No GPU available - using CPU (training will be slow)")

            # Provide helpful hints
            if platform.system() == 'Darwin':
                self.logger.warning("  Hint: MPS requires macOS 12.3+ and PyTorch 2.0+")
                self.logger.warning(f"  Current: macOS {platform.mac_ver()[0]}, PyTorch {torch.__version__}")
            elif platform.system() in ['Linux', 'Windows']:
                self.logger.warning("  Hint: Install CUDA-enabled PyTorch for GPU acceleration")
                self.logger.warning("  Visit: https://pytorch.org/get-started/locally/")

        return device

    def _set_seed(self):
        """Set random seed for reproducibility."""
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(self.config.seed)
        self.logger.debug(f"Random seed set to {self.config.seed}")

    def setup_tokenizer(self) -> Tokenizer:
        """Train or load BPE tokenizer.

        Returns:
            Tokenizer instance

        Raises:
            FileNotFoundError: If training data doesn't exist
            RuntimeError: If tokenizer training fails
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 1: TOKENIZER SETUP")
        self.logger.info("=" * 80)

        tokenizer_dir = Path(self.config.tokenizer_dir)
        tokenizer_dir.mkdir(exist_ok=True, parents=True)

        vocab_path = tokenizer_dir / "vocab.pkl"
        merges_path = tokenizer_dir / "merges.pkl"

        # Check if tokenizer exists
        if vocab_path.exists() and merges_path.exists():
            self.logger.info("Loading existing tokenizer...")
            try:
                vocab, merges = load_tokenizer(str(vocab_path), str(merges_path))
                self.logger.info(f"Loaded tokenizer with vocab size: {len(vocab)}")
            except Exception as e:
                self.logger.error(f"Failed to load tokenizer: {e}")
                raise RuntimeError(f"Tokenizer loading failed: {e}")
        else:
            # Train new tokenizer
            self.logger.info("Training new BPE tokenizer...")
            train_file = Path(self.config.data_dir) / self.config.train_file

            if not train_file.exists():
                raise FileNotFoundError(f"Training file not found: {train_file}")

            self.logger.info(f"Input file: {train_file}")
            self.logger.info(f"Target vocab size: {self.config.vocab_size}")
            self.logger.info(f"Special tokens: {self.config.special_tokens}")

            try:
                start_time = time.time()
                vocab, merges = train_bpe_tokenizer(
                    input_path=str(train_file),
                    vocab_size=self.config.vocab_size,
                    special_tokens=self.config.special_tokens,
                    verbose=(self.logger.level <= logging.INFO)
                )
                elapsed = time.time() - start_time

                self.logger.info(f"Tokenizer training completed in {elapsed:.2f}s")
                self.logger.info(f"Final vocabulary size: {len(vocab)}")
                self.logger.info(f"Number of merges: {len(merges)}")

                # Save tokenizer
                self.logger.info("Saving tokenizer...")
                save_tokenizer(vocab, merges, str(vocab_path), str(merges_path))
                self.logger.info(f"Saved to {vocab_path} and {merges_path}")

            except Exception as e:
                self.logger.error(f"Tokenizer training failed: {e}")
                self.logger.debug(traceback.format_exc())
                raise RuntimeError(f"Tokenizer training failed: {e}")

        self.tokenizer = Tokenizer(vocab, merges)
        self.logger.debug(f"Tokenizer instance created")
        return self.tokenizer

    def tokenize_datasets(self) -> Tuple[np.ndarray, np.ndarray]:
        """Tokenize training and validation datasets.

        Returns:
            Tuple of (train_tokens, val_tokens) as numpy arrays

        Raises:
            RuntimeError: If tokenizer not initialized or tokenization fails
        """
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer must be initialized first")

        self.logger.info("=" * 80)
        self.logger.info("STEP 2: TOKENIZE DATASETS")
        self.logger.info("=" * 80)

        data_dir = Path(self.config.data_dir)
        train_data_path = data_dir / "train_tokens.npy"
        val_data_path = data_dir / "val_tokens.npy"

        def tokenize_and_save(input_file: str, output_path: Path, description: str) -> np.ndarray:
            """Helper to tokenize and save a dataset."""
            if output_path.exists():
                self.logger.info(f"{description} tokens already exist")
                tokens = np.load(output_path)
                self.logger.info(f"  Loaded {len(tokens):,} tokens from {output_path}")
                return tokens

            self.logger.info(f"Tokenizing {description}...")
            input_path = data_dir / input_file

            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_path}")

            try:
                start_time = time.time()

                # Read file
                self.logger.debug(f"Reading {input_path}...")
                with open(input_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                self.logger.info(f"  Read {len(text):,} characters")

                # Tokenize
                self.logger.debug("Tokenizing text...")
                tokens = self.tokenizer.encode(text)
                self.logger.info(f"  Tokenized to {len(tokens):,} tokens")
                self.logger.info(f"  Compression ratio: {len(text) / len(tokens):.2f} chars/token")

                # Convert and save
                self.logger.debug("Converting to numpy array...")
                tokens_array = np.array(tokens, dtype=np.uint16)

                self.logger.debug(f"Saving to {output_path}...")
                np.save(output_path, tokens_array)

                elapsed = time.time() - start_time
                self.logger.info(f"  Completed in {elapsed:.2f}s")
                self.logger.info(f"  Saved to {output_path}")

                return tokens_array

            except Exception as e:
                self.logger.error(f"Tokenization failed for {description}: {e}")
                self.logger.debug(traceback.format_exc())
                raise RuntimeError(f"Tokenization failed: {e}")

        # Tokenize both datasets
        train_tokens = tokenize_and_save(
            self.config.train_file,
            train_data_path,
            "Training data"
        )

        val_tokens = tokenize_and_save(
            self.config.val_file,
            val_data_path,
            "Validation data"
        )

        self.logger.info(f"\nDataset Statistics:")
        self.logger.info(f"  Training tokens: {len(train_tokens):,}")
        self.logger.info(f"  Validation tokens: {len(val_tokens):,}")
        self.logger.info(f"  Total tokens: {len(train_tokens) + len(val_tokens):,}")

        return train_tokens, val_tokens

    def initialize_model(self) -> TransformerLM:
        """Initialize the Transformer model.

        Returns:
            Initialized TransformerLM instance
        """
        self.logger.info("=" * 80)
        self.logger.info("STEP 3: INITIALIZE MODEL")
        self.logger.info("=" * 80)

        self._set_seed()

        self.logger.info("Creating Transformer model...")
        self.logger.debug(f"  vocab_size: {self.config.vocab_size}")
        self.logger.debug(f"  context_length: {self.config.context_length}")
        self.logger.debug(f"  d_model: {self.config.d_model}")
        self.logger.debug(f"  num_layers: {self.config.num_layers}")
        self.logger.debug(f"  num_heads: {self.config.num_heads}")
        self.logger.debug(f"  d_ff: {self.config.d_ff}")
        self.logger.debug(f"  rope_theta: {self.config.rope_theta}")

        try:
            self.model = TransformerLM(
                vocab_size=self.config.vocab_size,
                context_length=self.config.context_length,
                d_model=self.config.d_model,
                num_layers=self.config.num_layers,
                num_heads=self.config.num_heads,
                d_ff=self.config.d_ff,
                rope_theta=self.config.rope_theta,
                device=self.device,
            ).to(self.device)

            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            embedding_params = sum(p.numel() for name, p in self.model.named_parameters() if 'embedding' in name)
            non_embedding_params = total_params - embedding_params

            self.logger.info("\nModel Statistics:")
            self.logger.info(f"  Total parameters: {total_params:,}")
            self.logger.info(f"  Trainable parameters: {trainable_params:,}")
            self.logger.info(f"  Embedding parameters: {embedding_params:,}")
            self.logger.info(f"  Non-embedding parameters: {non_embedding_params:,}")
            self.logger.info(f"  Model size: ~{total_params * 4 / 1024**2:.2f} MB (float32)")

            return self.model

        except Exception as e:
            self.logger.error(f"Model initialization failed: {e}")
            self.logger.debug(traceback.format_exc())
            raise RuntimeError(f"Model initialization failed: {e}")

    def setup_training(self):
        """Setup training data and optimizer.

        Raises:
            RuntimeError: If model not initialized
        """
        if self.model is None:
            raise RuntimeError("Model must be initialized first")

        self.logger.info("=" * 80)
        self.logger.info("STEP 4: SETUP TRAINING")
        self.logger.info("=" * 80)

        # Load datasets with memory mapping
        data_dir = Path(self.config.data_dir)
        train_data_path = data_dir / "train_tokens.npy"
        val_data_path = data_dir / "val_tokens.npy"

        self.logger.info("Loading datasets (memory-mapped)...")
        try:
            self.train_data = np.load(train_data_path, mmap_mode='r')
            self.val_data = np.load(val_data_path, mmap_mode='r')

            self.logger.info(f"  Training data: {len(self.train_data):,} tokens")
            self.logger.info(f"  Validation data: {len(self.val_data):,} tokens")

        except Exception as e:
            self.logger.error(f"Failed to load tokenized data: {e}")
            raise RuntimeError(f"Data loading failed: {e}")

        # Initialize optimizer
        self.logger.info("\nInitializing optimizer...")
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            weight_decay=self.config.weight_decay,
        )

        self.logger.info(f"  Optimizer: AdamW")
        self.logger.info(f"  Learning rate: {self.config.learning_rate}")
        self.logger.info(f"  Min LR: {self.config.min_lr}")
        self.logger.info(f"  Betas: ({self.config.beta1}, {self.config.beta2})")
        self.logger.info(f"  Weight decay: {self.config.weight_decay}")
        self.logger.info(f"  Gradient clipping: {self.config.grad_clip}")
        self.logger.info(f"  Warmup iterations: {self.config.warmup_iters}")

        # Resume from checkpoint if specified
        if self.config.resume_from:
            self.logger.info(f"\nResuming from checkpoint: {self.config.resume_from}")
            try:
                checkpoint_data = load_checkpoint(self.model, self.optimizer, self.config.resume_from)
                self.start_iter = checkpoint_data.get('iteration', 0) + 1
                self.logger.info(f"  Resuming from iteration {self.start_iter}")
            except Exception as e:
                self.logger.error(f"Failed to load checkpoint: {e}")
                raise RuntimeError(f"Checkpoint loading failed: {e}")

    @torch.no_grad()
    def estimate_loss(self) -> Dict[str, float]:
        """Estimate training and validation loss.

        Returns:
            Dictionary with 'train' and 'val' loss values
        """
        self.model.eval()
        losses = {}

        for split, data in [("train", self.train_data), ("val", self.val_data)]:
            split_losses = []

            # Progress bar for evaluation
            eval_iter = tqdm(
                range(self.config.eval_iters),
                desc=f"Eval {split}",
                leave=False,
                disable=(self.logger.level > logging.INFO)
            )

            for _ in eval_iter:
                x, y = get_batch(
                    data,
                    self.config.batch_size,
                    self.config.context_length,
                    self.device
                )
                logits = self.model(x, apply_softmax=False)
                loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                split_losses.append(loss.item())

            losses[split] = np.mean(split_losses)

        self.model.train()
        return losses

    def train(self):
        """Main training loop.

        Raises:
            RuntimeError: If training setup incomplete
        """
        if self.model is None or self.optimizer is None:
            raise RuntimeError("Training setup incomplete. Call setup_training() first.")

        self.logger.info("=" * 80)
        self.logger.info("STEP 5: TRAINING")
        self.logger.info("=" * 80)
        self.logger.info(f"Max iterations: {self.config.max_iters:,}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Context length: {self.config.context_length}")

        total_tokens = self.config.batch_size * self.config.max_iters * self.config.context_length
        self.logger.info(f"Total tokens: {total_tokens:,}")
        self.logger.info("=" * 80)

        # Create checkpoint directory
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(exist_ok=True, parents=True)

        # Training state
        self.model.train()
        train_start_time = time.time()
        iter_start_time = time.time()

        # Progress bar
        pbar = tqdm(
            range(self.start_iter, self.config.max_iters),
            desc="Training",
            initial=self.start_iter,
            total=self.config.max_iters,
            disable=(self.logger.level > logging.INFO)
        )

        try:
            for iter_num in pbar:
                # Get learning rate
                lr = get_lr_cosine_schedule(
                    iter_num,
                    max_learning_rate=self.config.learning_rate,
                    min_learning_rate=self.config.min_lr,
                    warmup_iters=self.config.warmup_iters,
                    cosine_cycle_iters=self.config.max_iters,
                )

                # Update learning rate
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr

                # Evaluation
                if iter_num % self.config.eval_interval == 0 or iter_num == self.start_iter:
                    self.logger.info(f"\n[Iteration {iter_num}] Evaluating...")
                    losses = self.estimate_loss()
                    elapsed = time.time() - train_start_time

                    self.logger.info(f"  Train loss: {losses['train']:.4f}")
                    self.logger.info(f"  Val loss:   {losses['val']:.4f}")
                    self.logger.info(f"  Perplexity: {np.exp(losses['val']):.2f}")
                    self.logger.info(f"  Time: {self._format_time(elapsed)}")

                    self.iterations.append(iter_num)
                    self.train_losses.append(losses['train'])
                    self.val_losses.append(losses['val'])

                # Training step
                x, y = get_batch(
                    self.train_data,
                    self.config.batch_size,
                    self.config.context_length,
                    self.device
                )

                # Forward pass
                logits = self.model(x, apply_softmax=False)
                loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

                # Backward pass
                loss.backward()

                # Gradient clipping
                if self.config.grad_clip > 0:
                    gradient_clipping(self.model.parameters(), self.config.grad_clip)

                # Optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Update progress bar
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{lr:.2e}'})

                # Periodic logging
                if iter_num % self.config.log_interval == 0 and iter_num > self.start_iter:
                    elapsed = time.time() - iter_start_time
                    ms_per_iter = elapsed * 1000 / self.config.log_interval
                    tokens_per_sec = (self.config.batch_size * self.config.context_length *
                                     self.config.log_interval / elapsed)

                    self.logger.info(
                        f"[{iter_num:6d}/{self.config.max_iters}] "
                        f"loss: {loss.item():.4f} | "
                        f"lr: {lr:.2e} | "
                        f"{ms_per_iter:.1f}ms/iter | "
                        f"{tokens_per_sec:.0f} tok/s"
                    )
                    iter_start_time = time.time()

                # Save checkpoint
                if iter_num % self.config.checkpoint_interval == 0 and iter_num > self.start_iter:
                    checkpoint_path = checkpoint_dir / f"checkpoint_iter_{iter_num}.pt"
                    self.logger.info(f"\n[Iteration {iter_num}] Saving checkpoint...")

                    try:
                        config_dict = asdict(self.config)
                        save_checkpoint(self.model, self.optimizer, iter_num, str(checkpoint_path), config_dict)
                        self.logger.info(f"  Saved to {checkpoint_path}")
                    except Exception as e:
                        self.logger.error(f"  Failed to save checkpoint: {e}")

            pbar.close()

            # Final evaluation
            self.logger.info("\n" + "=" * 80)
            self.logger.info("FINAL EVALUATION")
            self.logger.info("=" * 80)

            losses = self.estimate_loss()
            self.logger.info(f"Final train loss: {losses['train']:.4f}")
            self.logger.info(f"Final val loss:   {losses['val']:.4f}")
            self.logger.info(f"Final perplexity: {np.exp(losses['val']):.2f}")

            # Save final checkpoint
            final_checkpoint = checkpoint_dir / "checkpoint_final.pt"
            self.logger.info(f"\nSaving final checkpoint to {final_checkpoint}")
            config_dict = asdict(self.config)
            save_checkpoint(self.model, self.optimizer, self.config.max_iters, str(final_checkpoint), config_dict)

            # Training complete
            total_time = time.time() - train_start_time
            self.logger.info("\n" + "=" * 80)
            self.logger.info("TRAINING COMPLETE")
            self.logger.info("=" * 80)
            self.logger.info(f"Total training time: {self._format_time(total_time)}")
            self.logger.info(f"Final checkpoint: {final_checkpoint}")

        except KeyboardInterrupt:
            self.logger.warning("\n\nTraining interrupted by user")
            self.logger.info("Saving emergency checkpoint...")

            emergency_checkpoint = checkpoint_dir / f"checkpoint_interrupted_iter_{iter_num}.pt"
            try:
                config_dict = asdict(self.config)
                save_checkpoint(self.model, self.optimizer, iter_num, str(emergency_checkpoint), config_dict)
                self.logger.info(f"Emergency checkpoint saved to {emergency_checkpoint}")
            except Exception as e:
                self.logger.error(f"Failed to save emergency checkpoint: {e}")

            raise

        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            self.logger.debug(traceback.format_exc())
            raise RuntimeError(f"Training failed: {e}")

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds into human-readable time string.

        Args:
            seconds: Time in seconds

        Returns:
            Formatted time string
        """
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds / 60:.1f}m"
        else:
            return f"{seconds / 3600:.2f}h"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Train a Transformer language model on TinyStories",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON configuration file"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )

    # Allow command-line overrides of config values
    parser.add_argument("--data-dir", type=str, help="Data directory")
    parser.add_argument("--max-iters", type=int, help="Maximum iterations")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    parser.add_argument("--checkpoint-dir", type=str, help="Checkpoint directory")
    parser.add_argument("--resume-from", type=str, help="Resume from checkpoint")
    parser.add_argument("--log-file", type=str, help="Path to save training logs (e.g., logs/training.log)")
    parser.add_argument("--use-wandb", action="store_true", help="Use Weights & Biases")
    parser.add_argument("--wandb-project", type=str, help="WandB project name")
    parser.add_argument("--wandb-run-name", type=str, help="WandB run name")

    return parser.parse_args()


def main():
    """Main training function.

    Run this script using uv:
        uv run train_transformer.py --config config_tinystories.json

    See module docstring for more usage examples.
    """
    # Parse arguments
    args = parse_args()

    # Load configuration
    if args.config:
        config = TrainingConfig.from_json(args.config)
        print(f"Loaded configuration from {args.config}")
    else:
        config = TrainingConfig()
        print("Using default configuration")

    # Apply command-line overrides
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.max_iters:
        config.max_iters = args.max_iters
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.checkpoint_dir:
        config.checkpoint_dir = args.checkpoint_dir
    if args.resume_from:
        config.resume_from = args.resume_from
    if args.log_file:
        config.log_file = args.log_file
    if args.use_wandb:
        config.use_wandb = True
    if args.wandb_project:
        config.wandb_project = args.wandb_project
    if args.wandb_run_name:
        config.wandb_run_name = args.wandb_run_name

    # Validate configuration
    is_valid, error_msg = config.validate()
    if not is_valid:
        print(f"Configuration validation failed: {error_msg}", file=sys.stderr)
        sys.exit(1)

    # Initialize trainer
    trainer = TransformerTrainer(config, log_level=args.log_level)

    try:
        # Run training pipeline
        trainer.setup_tokenizer()
        trainer.tokenize_datasets()
        trainer.initialize_model()
        trainer.setup_training()
        trainer.train()

    except Exception as e:
        trainer.logger.error(f"Training pipeline failed: {e}")
        trainer.logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()
