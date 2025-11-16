"""
Training utilities for neural network optimization and loss computation.

This module provides a comprehensive suite of utilities for training neural networks,
combining functionality for:

1. Loss Functions & Activations:
   - softmax: Numerically stable softmax computation
   - log_softmax: Log-softmax for improved numerical stability
   - cross_entropy: Cross-entropy loss computation

2. Optimizers:
   - SGD: Stochastic Gradient Descent with adaptive learning rate
   - AdamW: Adam optimizer with decoupled weight decay

3. Training Utilities:
   - get_batch: Sample batches from datasets for language modeling
   - gradient_clipping: Gradient clipping by L2 norm
   - get_lr_cosine_schedule: Cosine annealing learning rate schedule with warmup
   - save_checkpoint/load_checkpoint: Model and optimizer state serialization

All implementations are optimized for numerical stability and efficiency.

Example:
    >>> import torch
    >>> from cs336_basics.training_utility import AdamW, cross_entropy, get_lr_cosine_schedule
    >>>
    >>> # Create a simple model
    >>> model = torch.nn.Linear(10, 5)
    >>> optimizer = AdamW(model.parameters(), lr=1e-3)
    >>>
    >>> # Compute loss
    >>> logits = model(torch.randn(32, 10))
    >>> targets = torch.randint(0, 5, (32,))
    >>> loss = cross_entropy(logits, targets)
    >>>
    >>> # Optimize
    >>> optimizer.zero_grad()
    >>> loss.backward()
    >>> optimizer.step()
"""

import math
import os
from collections.abc import Callable, Iterable
from typing import BinaryIO, IO, Optional

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn


# ============================================================================
# Loss Functions and Activations
# ============================================================================


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Apply the softmax operation to a tensor along the specified dimension.

    Softmax converts raw logits into a probability distribution. This implementation
    uses the numerical stability trick of subtracting the maximum value from all
    elements before applying exponential to prevent overflow.

    The softmax function is defined as:
        softmax(x_i) = exp(x_i) / sum(exp(x_j)) for all j

    Args:
        x (torch.Tensor): Input tensor of any shape.
        dim (int): Dimension along which to apply softmax. The softmax operation
            will normalize values along this dimension to sum to 1.

    Returns:
        torch.Tensor: Output tensor with same shape as input, containing normalized
            probability distribution along the specified dimension. Values are in
            range [0, 1] and sum to 1 along the specified dimension.

    Example:
        >>> x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        >>> probs = softmax(x, dim=1)
        >>> print(probs)
        tensor([[0.0900, 0.2447, 0.6652],
                [0.0900, 0.2447, 0.6652]])
        >>> print(probs.sum(dim=1))
        tensor([1., 1.])

    Note:
        For computing log probabilities, use log_softmax instead of torch.log(softmax(x))
        for better numerical stability.
    """
    # Subtract maximum for numerical stability
    # keepdim=True ensures the shape is preserved for broadcasting
    max_vals = torch.max(x, dim=dim, keepdim=True)[0]
    x_stable = x - max_vals

    # Apply exponential
    exp_vals = torch.exp(x_stable)

    # Compute sum along the specified dimension
    sum_exp = torch.sum(exp_vals, dim=dim, keepdim=True)

    # Normalize to get probabilities
    return exp_vals / sum_exp


def log_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Apply the log-softmax operation to a tensor along the specified dimension.

    Log-softmax computes the logarithm of the softmax function in a numerically
    stable way. This is more efficient and stable than separately computing
    log(softmax(x)) because it cancels the exp and log operations.

    The log-softmax function is defined as:
        log_softmax(x) = log(softmax(x)) = x - log(sum(exp(x)))

    Args:
        x (torch.Tensor): Input tensor of any shape.
        dim (int): Dimension along which to apply log-softmax.

    Returns:
        torch.Tensor: Output tensor with same shape as input, containing
            log probabilities along the specified dimension. Values are
            negative (or zero) and can be exponentiated to recover probabilities.

    Example:
        >>> x = torch.tensor([[1.0, 2.0, 3.0]])
        >>> log_probs = log_softmax(x, dim=1)
        >>> print(log_probs)
        tensor([[-2.4076, -1.4076, -0.4076]])
        >>> # Verify: exp(log_probs) gives softmax(x)
        >>> print(torch.exp(log_probs))
        tensor([[0.0900, 0.2447, 0.6652]])

    Note:
        This function is commonly used with cross-entropy loss for better
        numerical stability.
    """
    # Subtract maximum for numerical stability
    max_vals = torch.max(x, dim=dim, keepdim=True)[0]
    x_stable = x - max_vals

    # Compute log(sum(exp(x_stable)))
    log_sum_exp = torch.log(torch.sum(torch.exp(x_stable), dim=dim, keepdim=True))

    # log_softmax = x_stable - log(sum(exp(x_stable)))
    return x_stable - log_sum_exp


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute the cross-entropy loss given logits and targets.

    Cross-entropy measures the dissimilarity between predicted probability
    distribution and the true distribution. For classification, it quantifies
    how well the model's predictions match the true labels.

    The cross-entropy loss is defined as:
        L = -log(softmax(logits)[target])

    This implementation uses log_softmax for numerical stability.

    Args:
        logits (torch.Tensor): Unnormalized logits of shape (..., num_classes).
            Can have arbitrary batch dimensions.
        targets (torch.Tensor): Target class indices of shape (...,) matching
            the batch dimensions of logits. Each value should be in range
            [0, num_classes - 1].

    Returns:
        torch.Tensor: Scalar tensor containing the average cross-entropy loss
            across all examples in the batch.

    Example:
        >>> # Binary classification example
        >>> logits = torch.tensor([[2.0, 1.0], [1.0, 2.0]])  # 2 examples, 2 classes
        >>> targets = torch.tensor([0, 1])  # True labels
        >>> loss = cross_entropy(logits, targets)
        >>> print(f"Loss: {loss:.4f}")
        Loss: 0.3133

        >>> # Multi-class example with batch dimensions
        >>> logits = torch.randn(4, 8, 10)  # batch=4, seq_len=8, vocab=10
        >>> targets = torch.randint(0, 10, (4, 8))
        >>> loss = cross_entropy(logits, targets)

    Note:
        - This function automatically handles any number of batch dimensions.
        - The loss is averaged over all examples (mean reduction).
        - For numerical stability, this uses log_softmax internally rather than
          computing log(softmax(x)) separately.
    """
    # Compute log probabilities using log_softmax (numerically stable)
    log_probs = log_softmax(logits, dim=-1)

    # Get the log probability for the target class for each example
    # Flatten batch dimensions to handle any number of batch dims
    batch_shape = logits.shape[:-1]
    log_probs_flat = log_probs.view(-1, log_probs.size(-1))
    targets_flat = targets.view(-1)

    batch_indices = torch.arange(log_probs_flat.size(0), device=logits.device)
    target_log_probs = log_probs_flat[batch_indices, targets_flat]

    # Reshape back to original batch shape
    target_log_probs = target_log_probs.view(batch_shape)

    # Cross entropy: -log(softmax(o)[target]) = -log_prob[target]
    cross_entropy_loss = -target_log_probs

    # Return average across all batch dimensions
    return cross_entropy_loss.mean()


# ============================================================================
# Optimizers
# ============================================================================


class SGD(torch.optim.Optimizer):
    """
    Stochastic Gradient Descent optimizer with adaptive learning rate.

    This implements a variant of SGD where the learning rate is scaled by
    1/sqrt(t+1) where t is the number of steps taken for each parameter.
    This adaptive scaling can help with convergence.

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float, optional): Base learning rate. Default: 1e-3.

    Raises:
        ValueError: If lr is negative.

    Example:
        >>> model = torch.nn.Linear(10, 5)
        >>> optimizer = SGD(model.parameters(), lr=0.01)
        >>>
        >>> # Training loop
        >>> for inputs, targets in dataloader:
        ...     optimizer.zero_grad()
        ...     outputs = model(inputs)
        ...     loss = criterion(outputs, targets)
        ...     loss.backward()
        ...     optimizer.step()

    Note:
        The effective learning rate at step t is: lr / sqrt(t + 1)
    """

    def __init__(self, params, lr: float = 1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        """
        Perform a single optimization step.

        Args:
            closure (callable, optional): A closure that re-evaluates the model
                and returns the loss. Optional for most optimizers.

        Returns:
            Optional loss value if closure is provided, None otherwise.
        """
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data

                # Adaptive learning rate: lr / sqrt(t + 1)
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss


class AdamW(torch.optim.Optimizer):
    """
    Implements AdamW optimizer.

    Initialize learnable parameters θ
    m ← 0 (Initial value of the first moment vector; same shape as θ)
    v ← 0 (Initial value of the second moment vector; same shape as θ)
    for t = 1, ..., T do
        Sample batch of data B_t
        g ← ∇_θ ℓ(θ; B_t) (Compute the gradient of the loss at the current time step)
        m ← β₁m + (1 - β₁)g (Update the first moment estimate)
        v ← β₂v + (1 - β₂)g² (Update the second moment estimate)
        α_t ← α √(1-(β₂)^t) / (1-(β₁)^t) (Compute adjusted α for iteration t)
        θ ← θ - α_t m / √(v+ε) (Update the parameters)
        θ ← θ - αλθ (Apply weight decay)
    end for

    Note that t starts at 1.

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float, optional): Learning rate (α). Default: 1e-3.
        betas (Tuple[float, float], optional): Coefficients (β₁, β₂) for computing
            running averages of gradient and its square. Default: (0.9, 0.999).
        eps (float, optional): Term added to denominator for numerical stability (ε).
            Default: 1e-8.
        weight_decay (float, optional): Weight decay coefficient (λ). Default: 0.01.

    Raises:
        ValueError: If lr, eps, betas, or weight_decay are invalid.

    Example:
        >>> model = torch.nn.Linear(10, 5)
        >>> optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        >>>
        >>> # Training loop
        >>> for inputs, targets in dataloader:
        ...     optimizer.zero_grad()
        ...     outputs = model(inputs)
        ...     loss = criterion(outputs, targets)
        ...     loss.backward()
        ...     optimizer.step()
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Perform a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.

        Returns:
            Optional loss value if closure is provided, None otherwise.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad

                # Get or initialize state for this parameter
                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1

                # m ← β₁m + (1 - β₁)g (Update the first moment estimate)
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                # v ← β₂v + (1 - β₂)g² (Update the second moment estimate)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # α_t ← α √(1-(β₂)^t) / (1-(β₁)^t) (Compute adjusted α for iteration t)
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                alpha_t = lr * math.sqrt(bias_correction2) / bias_correction1

                # θ ← θ - α_t m / √(v+ε) (Update the parameters)
                denom = exp_avg_sq.sqrt().add_(eps)
                p.addcdiv_(exp_avg, denom, value=-alpha_t)

                # θ ← θ - αλθ (Apply weight decay)
                if weight_decay != 0:
                    p.add_(p, alpha=-lr * weight_decay)

        return loss


# ============================================================================
# Other Training Utilities
# ============================================================================


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample language modeling input sequences and their corresponding labels from a dataset.

    This function randomly samples starting positions in the dataset and extracts
    sequences of length `context_length` for inputs, with labels being the same
    sequences shifted by one position (for next-token prediction).

    The function supports both in-memory numpy arrays and memory-mapped arrays
    (created via np.memmap or np.load with mmap_mode='r'). Memory-mapped arrays
    allow working with datasets too large to fit in RAM by lazily loading data
    on-demand as it's accessed using the Unix mmap system call.

    Args:
        dataset (np.ndarray): 1D numpy array of integer token IDs. Can be either:
            - Regular numpy array: Entire dataset loaded in memory
            - Memory-mapped array: Large datasets that don't fit in memory
              (created with np.memmap or np.load(..., mmap_mode='r'))
              The dtype should match the array that was saved.
        batch_size (int): Number of sequences to sample (batch size).
        context_length (int): Length of each input sequence.
        device (str, optional): PyTorch device string (e.g., 'cpu', 'cuda:0')
            indicating where to place the tensors. Default: 'cpu'.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Two LongTensors of shape
            (batch_size, context_length):
            - First tensor: Input sequences (x)
            - Second tensor: Target sequences (y), shifted by 1 position

    Example:
        >>> import numpy as np
        >>> # In-memory dataset
        >>> dataset = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        >>> x, y = get_batch(dataset, batch_size=2, context_length=3, device='cpu')
        >>> # x might be: [[1, 2, 3], [4, 5, 6]]
        >>> # y would be: [[2, 3, 4], [5, 6, 7]]
        >>> print(x.shape, y.shape)
        torch.Size([2, 3]) torch.Size([2, 3])
        >>>
        >>> # Memory-mapped dataset (for large files that don't fit in RAM)
        >>> # If saved with np.save('tokens.npy', data):
        >>> large_dataset = np.load('tokens.npy', mmap_mode='r')
        >>> # Or directly with memmap (specify dtype to match the saved array):
        >>> # large_dataset = np.memmap('tokens.dat', dtype='int64', mode='r')
        >>> x, y = get_batch(large_dataset, batch_size=32, context_length=512)
        >>>
        >>> # Verify data integrity after loading:
        >>> assert large_dataset.max() < vocab_size, "Data may be corrupted!"

    Note:
        - The function ensures valid sampling by limiting start indices to prevent
          going beyond the dataset bounds.
        - For a dataset of length N and context_length C, valid start indices are
          in range [0, N - C - 1].
        - Labels are the inputs shifted by 1 position (next token prediction).
        - Memory-mapped arrays use the Unix mmap system call to map files to virtual
          memory, allowing you to "pretend" you have the entire dataset in memory
          while only loading accessed portions on-demand.
        - When using np.memmap or np.load with mmap_mode='r', ensure the dtype
          matches the array that was saved to avoid data corruption.
        - It's recommended to verify memory-mapped data integrity by checking that
          values are within the expected vocabulary size range.

    Raises:
        RuntimeError: If device is invalid or unavailable.

    Performance Tips:
        - For datasets larger than available RAM (e.g., >10GB), use memory-mapping:
          dataset = np.load('data.npy', mmap_mode='r')
        - Verify data after loading: assert dataset.max() < vocab_size
        - Memory-mapped arrays have minimal memory overhead; only sampled batches
          are loaded into RAM.
    """
    # Calculate the maximum valid starting index
    # We need context_length tokens for input and 1 more for the label
    max_start_idx = len(dataset) - context_length - 1

    # Randomly sample starting indices uniformly
    start_indices = np.random.randint(0, max_start_idx + 1, size=batch_size)

    # Extract sequences for each sampled starting position
    # Note: For memory-mapped arrays, this triggers lazy loading of only the
    # accessed portions from disk via the mmap system call, making it efficient
    # for large datasets that don't fit in RAM
    x = np.stack([dataset[i:i + context_length] for i in start_indices])
    y = np.stack([dataset[i + 1:i + context_length + 1] for i in start_indices])

    # Convert to PyTorch tensors and move to specified device
    # For memory-mapped arrays, this forces loading the selected data into memory
    x = torch.from_numpy(x).long().to(device)
    y = torch.from_numpy(y).long().to(device)

    return x, y


def gradient_clipping(
    parameters: Iterable[nn.Parameter],
    max_l2_norm: float,
) -> None:
    """
    Clip gradients of parameters to have L2 norm at most max_l2_norm.

    This implements gradient clipping by global norm, which computes the L2 norm
    of the concatenated gradients across all parameters and scales them down
    proportionally if the total norm exceeds max_l2_norm. This helps prevent
    gradient explosion during training.

    The scaling is computed as:
        clip_coef = max_l2_norm / (total_norm + ε)
        if clip_coef < 1: gradient *= clip_coef

    Args:
        parameters (Iterable[nn.Parameter]): Collection of trainable parameters
            whose gradients should be clipped.
        max_l2_norm (float): Maximum L2 norm for the combined gradients. Must be
            positive.

    Returns:
        None. The gradients are modified in-place.

    Example:
        >>> model = torch.nn.Linear(10, 5)
        >>> # ... compute loss and call loss.backward() ...
        >>> gradient_clipping(model.parameters(), max_l2_norm=1.0)
        >>> optimizer.step()

    Note:
        - Only parameters with non-None gradients are included in the computation.
        - If no parameters have gradients, the function returns immediately.
        - The clipping is applied globally across all parameters, not per-parameter.
        - A small epsilon (1e-6) is added to prevent division by zero.

    """
    # Collect all gradients that are not None
    gradients = []
    for param in parameters:
        if param.grad is not None:
            gradients.append(param.grad)

    if not gradients:
        return

    # Compute the global L2 norm of all gradients
    # ||g|| = sqrt(sum(||g_i||²)) where g_i are individual parameter gradients
    total_norm = torch.sqrt(
        sum(torch.sum(grad ** 2) for grad in gradients)
    )

    # Compute the clipping coefficient
    # If total_norm <= max_l2_norm, clip_coef >= 1 and no clipping occurs
    clip_coef = max_l2_norm / (total_norm + 1e-6)

    # Only clip if total_norm exceeds max_l2_norm
    if clip_coef < 1.0:
        for grad in gradients:
            grad.mul_(clip_coef)


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    Compute learning rate at a given iteration using cosine annealing with linear warmup.

    This implements the cosine annealing learning rate schedule used to train LLaMA.
    The scheduler takes the current step t and returns the learning rate to use for
    the gradient update at step t.

    The cosine annealing learning rate schedule takes:
    - (i) the current iteration t
    - (ii) the maximum learning rate α_max
    - (iii) the minimum (final) learning rate α_min
    - (iv) the number of warm-up iterations T_w
    - (v) the number of cosine annealing iterations T_c

    The learning rate at iteration t is defined as:

    (Warm-up) If t < T_w, then α_t = (t/T_w) * α_max.

    (Cosine annealing) If T_w ≤ t ≤ T_c, then:
        α_t = α_min + (1/2) * (1 + cos((t-T_w)/(T_c-T_w) * π)) * (α_max - α_min).

    (Post-annealing) If t > T_c, then α_t = α_min.

    Args:
        it (int): Current iteration number t.
        max_learning_rate (float): Maximum learning rate α_max, reached at the
            end of warmup phase.
        min_learning_rate (float): Minimum/final learning rate α_min, used during
            and after cosine annealing.
        warmup_iters (int): Number of warmup iterations T_w.
        cosine_cycle_iters (int): Number of cosine annealing iterations T_c.
            After this iteration, learning rate stays constant at α_min.

    Returns:
        float: Learning rate α_t at iteration t.

    Example:
        >>> # Create a learning rate schedule
        >>> max_lr = 1e-3
        >>> min_lr = 1e-5
        >>> warmup = 1000
        >>> cycle = 10000
        >>>
        >>> # Get learning rate at different iterations
        >>> lr_0 = get_lr_cosine_schedule(0, max_lr, min_lr, warmup, cycle)
        >>> lr_warmup_end = get_lr_cosine_schedule(warmup, max_lr, min_lr, warmup, cycle)
        >>> lr_mid = get_lr_cosine_schedule(5000, max_lr, min_lr, warmup, cycle)
        >>>
        >>> print(f"Iteration 0: {lr_0:.2e}")  # Warming up
        >>> print(f"Iteration {warmup}: {lr_warmup_end:.2e}")  # max_lr
        >>> print(f"Iteration 5000: {lr_mid:.2e}")  # Cosine annealing

    Reference:
        LLaMA: Open and Efficient Foundation Language Models (Touvron et al., 2023)
    """
    # Phase 1: Warm-up
    # If t < T_w, then α_t = (t/T_w) * α_max
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate

    # Phase 2: Cosine annealing
    # If T_w ≤ t ≤ T_c, then α_t = α_min + (1/2) * (1 + cos((t-T_w)/(T_c-T_w) * π)) * (α_max - α_min)
    if it <= cosine_cycle_iters:
        # Compute progress through cosine cycle: (t - T_w) / (T_c - T_w)
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)

        # Cosine annealing formula
        # When progress = 0: cos(0) = 1, so α_t = α_max
        # When progress = 0.5: cos(π/2) = 0, so α_t = (α_max + α_min) / 2
        # When progress = 1: cos(π) = -1, so α_t = α_min
        return min_learning_rate + 0.5 * (1 + math.cos(progress * math.pi)) * (max_learning_rate - min_learning_rate)

    # Phase 3: Post-annealing
    # If t > T_c, then α_t = α_min
    return min_learning_rate


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
    model_config: dict = None,
) -> None:
    """
    Save model, optimizer, and training iteration state to a checkpoint file.

    This function serializes the complete training state, allowing you to resume
    training from the exact point where it was interrupted. The checkpoint includes:
    - Model parameters (weights and biases)
    - Optimizer state (momentum buffers, learning rates, etc.)
    - Current iteration number
    - Optional model configuration (for easier loading during inference)

    Args:
        model (nn.Module): Model whose state should be serialized.
        optimizer (torch.optim.Optimizer): Optimizer whose state should be serialized.
        iteration (int): Current training iteration number. Used to track progress
            and resume training correctly.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object
            where the checkpoint should be saved.
        model_config (dict, optional): Dictionary containing model architecture
            configuration (e.g., vocab_size, d_model, num_layers, etc.).
            If provided, this will be saved in the checkpoint to make it easier
            to reconstruct the model during inference. Default: None.

    Returns:
        None

    Example:
        >>> from cs336_basics.transformer_lm import TransformerLM
        >>> model = TransformerLM(vocab_size=1000, d_model=512, num_layers=6, ...)
        >>> optimizer = AdamW(model.parameters())
        >>>
        >>> # Save with model config for easier loading
        >>> config = {
        ...     'vocab_size': 1000,
        ...     'd_model': 512,
        ...     'num_layers': 6,
        ...     'num_heads': 8,
        ...     'd_ff': 2048,
        ...     'context_length': 512,
        ... }
        >>> save_checkpoint(model, optimizer, iteration=1000,
        ...                 out="checkpoint.pt", model_config=config)

    Note:
        - The checkpoint is saved using torch.save in PyTorch's native format
        - The file can be loaded using load_checkpoint
        - For distributed training, typically only one process should save checkpoints
        - Saving model_config is recommended for inference/generation use cases

    See Also:
        load_checkpoint: Load a saved checkpoint
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration,
    }

    # Add model configuration if provided
    if model_config is not None:
        checkpoint['model_config'] = model_config

    torch.save(checkpoint, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Load model and optimizer state from a checkpoint file.

    This function restores the complete training state from a previously saved
    checkpoint, allowing you to resume training. It loads:
    - Model parameters into the provided model
    - Optimizer state into the provided optimizer
    - Iteration number (returned)

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object
            to the checkpoint file.
        model (nn.Module): Model instance to load parameters into. Must have the
            same architecture as the model that was saved.
        optimizer (torch.optim.Optimizer): Optimizer instance to load state into.
            Should be the same type as the one that was saved.

    Returns:
        int: The iteration number that was saved in the checkpoint. Use this to
            resume training from the correct iteration.

    Example:
        >>> # Create fresh model and optimizer
        >>> model = torch.nn.Linear(10, 5)
        >>> optimizer = AdamW(model.parameters())
        >>>
        >>> # Load from checkpoint
        >>> iteration = load_checkpoint("checkpoint_1000.pt", model, optimizer)
        >>> print(f"Resuming from iteration {iteration}")
        >>>
        >>> # Continue training
        >>> for i in range(iteration, 10000):
        ...     # ... training code ...

    Note:
        - The checkpoint is loaded to CPU first (map_location='cpu') for compatibility
        - Model and optimizer must be created before loading
        - The architecture must match the saved checkpoint
        - After loading, call model.to(device) if using GPU

    Raises:
        FileNotFoundError: If the checkpoint file doesn't exist
        RuntimeError: If the checkpoint format is incompatible

    See Also:
        save_checkpoint: Save a checkpoint
    """
    checkpoint = torch.load(src, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']


# ============================================================================
# Module exports
# ============================================================================

__all__ = [
    # Loss functions and activations
    'softmax',
    'log_softmax',
    'cross_entropy',
    # Optimizers
    'SGD',
    'AdamW',
    # Training utilities
    'get_batch',
    'gradient_clipping',
    'get_lr_cosine_schedule',
    'save_checkpoint',
    'load_checkpoint',
]
