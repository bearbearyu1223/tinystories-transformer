import torch
import torch.nn as nn
from .embedding import Embedding
from .transformer_block import TransformerBlock
from .rmsnorm import RMSNorm
from .linear import Linear
from .rope import RotaryPositionalEmbedding
from .training_utility import softmax


class TransformerLM(nn.Module):
    """
    A Transformer language model as described in Figure 1.
    
    Architecture (from bottom to top):
    1. Inputs (token IDs)
    2. Token Embedding
    3. Multiple Transformer Blocks (num_layers)
    4. Norm (RMSNorm)
    5. Linear (Output Embedding) 
    6. Softmax
    7. Output Probabilities
    """
    
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int, 
        num_layers: int, 
        num_heads: int, 
        d_ff: int, 
        rope_theta: float = 10000.0,
        device=None, 
        dtype=None
    ):
        """
        Construct the Transformer language model.
        
        Args:
            vocab_size: int - The size of the vocabulary
            context_length: int - The maximum context length 
            d_model: int - Dimensionality of the model
            num_layers: int - The number of Transformer blocks to use
            num_heads: int - Number of heads to use in multi-head self-attention
            d_ff: int - Dimensionality of the position-wise feed-forward inner layer
            rope_theta: float - RoPE parameter (default: 10000.0)
            device: torch.device | None = None - Device to store parameters on
            dtype: torch.dtype | None = None - Data type of parameters
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        
        # Token Embedding
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        
        # Transformer Blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, device=device, dtype=dtype) 
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.ln_f = RMSNorm(d_model, device=device, dtype=dtype)
        
        # Output projection (Linear - Output Embedding)
        # Note: This is often tied to token embeddings in practice, but implementing separately
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
        
        # RoPE module
        d_k = d_model // num_heads
        self.rope = RotaryPositionalEmbedding(
            theta=rope_theta, 
            d_k=d_k, 
            max_seq_len=context_length, 
            device=device
        )
    
    def forward(self, input_ids: torch.Tensor, apply_softmax: bool = True) -> torch.Tensor:
        """
        Apply the Transformer language model.
        
        Args:
            input_ids: torch.Tensor - Input token IDs of shape (batch_size, seq_len)
            apply_softmax: bool - Whether to apply softmax to get probabilities (default: True)
            
        Returns:
            torch.Tensor - Output probabilities of shape (batch_size, seq_len, vocab_size)
                          or logits if apply_softmax=False
        """
        batch_size, seq_len = input_ids.shape
        
        # Generate token positions for RoPE
        token_positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Token Embedding
        x = self.token_embeddings(input_ids)  # (batch_size, seq_len, d_model)
        
        # Apply Transformer blocks
        for layer in self.layers:
            x = layer(x, rope=self.rope, token_positions=token_positions)
        
        # Final layer norm
        x = self.ln_f(x)  # (batch_size, seq_len, d_model)
        
        # Output projection
        logits = self.lm_head(x)  # (batch_size, seq_len, vocab_size)
        
        # Apply softmax if requested
        if apply_softmax:
            # Apply softmax over the vocabulary dimension (last dimension)
            output_probs = softmax(logits, dim=-1)
            return output_probs
        else:
            return logits