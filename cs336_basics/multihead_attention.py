import torch
import torch.nn as nn
from .linear import Linear
from .attention import scaled_dot_product_attention
from .rope import RotaryPositionalEmbedding


class MultiHeadSelfAttention(nn.Module):
    """
    Causal Multi-Head Self-Attention module.
    
    Implements the multi-head self-attention mechanism with causal masking
    to prevent attending to future tokens.
    """
    
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        """
        Construct the Multi-Head Self-Attention module.
        
        Args:
            d_model: int - Dimensionality of the Transformer block inputs
            num_heads: int - Number of heads to use in multi-head self-attention
            device: torch.device | None = None - Device to store parameters on
            dtype: torch.dtype | None = None - Data type of parameters
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Following Vaswani et al., d_k = d_v = d_model / num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        
        # Linear projections for Q, K, V
        # WQ, WK, WV have shape (d_model, d_model) since we batch all heads
        self.W_q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_k = Linear(d_model, d_model, device=device, dtype=dtype) 
        self.W_v = Linear(d_model, d_model, device=device, dtype=dtype)
        
        # Output projection WO has shape (d_model, d_model)
        self.W_o = Linear(d_model, d_model, device=device, dtype=dtype)
    
    def forward(self, x: torch.Tensor, rope: RotaryPositionalEmbedding = None, token_positions: torch.Tensor = None) -> torch.Tensor:
        """
        Apply multi-head self-attention with causal masking.
        
        Args:
            x: torch.Tensor - Input tensor of shape (batch_size, seq_len, d_model)
            rope: RotaryPositionalEmbedding = None - Optional RoPE module
            token_positions: torch.Tensor = None - Token positions for RoPE
            
        Returns:
            torch.Tensor - Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Apply linear projections
        Q = self.W_q(x)  # (batch_size, seq_len, d_model)
        K = self.W_k(x)  # (batch_size, seq_len, d_model)
        V = self.W_v(x)  # (batch_size, seq_len, d_model)
        
        # Reshape to multi-head format
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k)  
        V = V.view(batch_size, seq_len, self.num_heads, self.d_v)
        
        # Transpose to (batch_size, num_heads, seq_len, d_k/d_v) for attention
        Q = Q.transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        K = K.transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        V = V.transpose(1, 2)  # (batch_size, num_heads, seq_len, d_v)
        
        # Apply RoPE if provided (only to Q and K, not V)
        if rope is not None and token_positions is not None:
            # Reshape for RoPE: (batch_size, num_heads, seq_len, d_k) -> (batch_size * num_heads, seq_len, d_k)
            Q_rope = Q.contiguous().view(batch_size * self.num_heads, seq_len, self.d_k)
            K_rope = K.contiguous().view(batch_size * self.num_heads, seq_len, self.d_k)
            
            # Expand token_positions to match
            token_positions_expanded = token_positions.unsqueeze(1).expand(batch_size, self.num_heads, seq_len).contiguous().view(batch_size * self.num_heads, seq_len)
            
            # Apply RoPE
            Q_rope = rope(Q_rope, token_positions_expanded)
            K_rope = rope(K_rope, token_positions_expanded)
            
            # Reshape back
            Q = Q_rope.view(batch_size, self.num_heads, seq_len, self.d_k)
            K = K_rope.view(batch_size, self.num_heads, seq_len, self.d_k)
        
        # Create causal mask: lower triangular matrix
        # True means attend, False means don't attend
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
        causal_mask = ~causal_mask  # Invert: True means attend, False means don't attend
        
        # Apply scaled dot-product attention
        attn_output = scaled_dot_product_attention(Q, K, V, causal_mask)
        
        # Transpose back and reshape
        attn_output = attn_output.transpose(1, 2)  # (batch_size, seq_len, num_heads, d_v)
        attn_output = attn_output.contiguous().view(batch_size, seq_len, d_model)
        
        # Apply output projection
        output = self.W_o(attn_output)
        
        return output