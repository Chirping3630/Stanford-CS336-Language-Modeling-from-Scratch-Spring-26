import numpy as np
import torch
import torch.nn as nn
import einx


class Linear(nn.Module):
    def __init__(self, in_features : int, out_features : int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        σ = np.sqrt(2/(in_features + out_features))
        μ = 0
        w = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.trunc_normal_(w, mean=μ, std=σ, a = -3 * σ, b = 3 * σ)
        self.weight = w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einx.dot("out_features in_features, ... in_features -> ... out_features", self.weight, x)