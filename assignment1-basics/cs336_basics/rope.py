import torch
import torch.nn as nn
import einx
from jaxtyping import Bool, Float, Int
from torch import Tensor

class Rope(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.d_k = d_k
        seq_i = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        seq_k = torch.pow(theta, -torch.arange(0, d_k, 2, device=device, dtype=torch.float32)/d_k)
        buffer = einx.dot("i, k -> i k", seq_i, seq_k)
        buffer = buffer.to(device)
        self.register_buffer("cos_buffer", torch.cos(buffer), persistent=False)
        self.register_buffer("sin_buffer", torch.sin(buffer), persistent=False)

    def forward(self, x: Float[Tensor, "... sequence_length d_k"], 
                token_positions: Int[Tensor, " ... sequence_length"]
                ) -> Float[Tensor, " ... sequence_length d_k"]:
        v = torch.empty(*x.shape)
        v[..., 0::2] = x[..., 0::2] * self.cos_buffer[token_positions] - x[..., 1::2] * self.sin_buffer[token_positions]
        v[..., 1::2] = x[..., 0::2] * self.sin_buffer[token_positions] + x[..., 1::2] * self.cos_buffer[token_positions]
        return v