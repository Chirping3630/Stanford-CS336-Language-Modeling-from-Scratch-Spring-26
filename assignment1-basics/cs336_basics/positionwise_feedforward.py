import torch
import torch.nn as nn
import einx
from cs336_basics.linear import Linear

def silu(x):
    return torch.sigmoid(x) * x 

class Positionwise_feedforward(nn.Module):
    def __init__(self, d_model:int, d_ff:int):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x):
        x1 = einx.dot("d_ff d_model, ... d_model -> ... d_ff", self.w1.weight, x)
        x3 = einx.dot("d_ff d_model, ... d_model -> ... d_ff", self.w3.weight, x)
        y = silu(x1) * x3
        return einx.dot("d_model d_ff, ... d_ff -> ... d_model", self.w2.weight, y)