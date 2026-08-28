import torch
from torch import vmap

def softmax(in_features, dim):
    def s(x):
        x = x - torch.max(x, dim=-1, keepdim=True).values
        return torch.exp(x) / torch.sum(torch.exp(x), dim=-1, keepdim=True)

    y = in_features.transpose(dim, -1)
    return vmap(s)(y).transpose(dim, -1)