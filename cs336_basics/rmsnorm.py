import torch
import torch.nn as nn
from torch import vmap

class Rmsnorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        rms_a = torch.sqrt(1/self.d_model * torch.sum(torch.square(x), dim=-1, keepdim=True) + self.eps)
        return self.weight * (1/rms_a * x)