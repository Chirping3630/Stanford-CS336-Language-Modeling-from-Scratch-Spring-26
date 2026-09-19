import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    inputs = inputs - torch.max(inputs, dim=-1, keepdim=True).values
    s = torch.log(torch.sum(torch.exp(inputs.to(torch.float32)), dim=-1))
    t = torch.gather(inputs, dim = -1, index=targets.unsqueeze(-1))
    return torch.mean(s - t)