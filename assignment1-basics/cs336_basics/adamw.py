from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class Adamw(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9,0.999), eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "weight_decay":weight_decay, "betas":betas, "eps":eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            weight_decay = group["weight_decay"]
            betas = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                t = state.get("t", 1)  # Get iteration number from the state, or 0.
                if "m" not in state:
                    state["m"] = torch.zeros_like(grad)
                m = state["m"]
                if "v" not in state:
                    state["v"] = torch.zeros_like(grad)
                v = state["v"]
                alpha_t = lr * math.sqrt(1 - betas[1] ** t)/(1-betas[0] ** t)
                p.data.mul_(1 - lr * weight_decay)
                m *= betas[0]
                m.add_(grad, alpha=1-betas[0])
                v *= betas[1]
                v.addcmul_(grad, grad, value=1-betas[1])
                p.data.addcdiv_(m , v.sqrt() + eps, value=-alpha_t)  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number.
        return loss