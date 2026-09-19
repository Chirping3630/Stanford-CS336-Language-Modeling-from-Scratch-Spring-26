from collections.abc import Iterable
import torch
import math

@torch.no_grad()
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    eps = 1e-6
    sum_of_sq = 0
    parameters = list(parameters)
    for p in parameters:
        if p.grad is None:
            continue
        sum_of_sq += torch.pow(p.grad, 2).sum()
    l2_norm = math.sqrt(sum_of_sq)
    if l2_norm > max_l2_norm:
        l = max_l2_norm / (l2_norm + eps)
        for p in parameters:
            if p.grad is None:
                continue
            p.grad *= l
