import torch
import torch.nn as nn
from .linear import Linear


def silu(x: torch.Tensor) -> torch.Tensor:
    """
    SiLU (Swish) activation function: SiLU(x) = x * sigmoid(x) = x / (1 + e^(-x))
    """
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """
    SwiGLU: SiLU-based Gated Linear Unit
    
    FFN(x) = SwiGLU(x, W1, W2, W3) = W2(SiLU(W1x) ⊙ W3x)
    where ⊙ represents element-wise multiplication
    """
    
    def __init__(self, d_model: int, d_ff: int = None, device=None, dtype=None):
        """
        Construct the SwiGLU module.
        
        Args:
            d_model: int - Input/output dimension
            d_ff: int = None - Inner feed-forward dimension. If None, set to (8/3 * d_model) rounded to nearest multiple of 64
            device: torch.device | None = None - Device to store the parameters on
            dtype: torch.dtype | None = None - Data type of the parameters
        """
        super().__init__()
        self.d_model = d_model
        
        # Calculate d_ff if not provided: 8/3 * d_model, rounded to nearest multiple of 64
        if d_ff is None:
            d_ff = int(8/3 * d_model)
            # Round to nearest multiple of 64
            d_ff = ((d_ff + 31) // 64) * 64
        
        self.d_ff = d_ff
        
        # Three linear transformations: W1, W2, W3
        # W1, W3: d_model -> d_ff
        # W2: d_ff -> d_model
        self.W1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.W2 = Linear(d_ff, d_model, device=device, dtype=dtype)  
        self.W3 = Linear(d_model, d_ff, device=device, dtype=dtype)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply SwiGLU transformation.
        
        Args:
            x: torch.Tensor - Input tensor of shape (..., d_model)
            
        Returns:
            torch.Tensor - Output tensor of shape (..., d_model)
        """
        # SwiGLU(x, W1, W2, W3) = W2(SiLU(W1x) ⊙ W3x)
        w1_output = self.W1(x)  # (..., d_ff)
        w3_output = self.W3(x)  # (..., d_ff)
        
        # Apply SiLU to W1 output and element-wise multiply with W3 output
        gated = silu(w1_output) * w3_output  # (..., d_ff)
        
        # Final linear transformation
        return self.W2(gated)  # (..., d_model)