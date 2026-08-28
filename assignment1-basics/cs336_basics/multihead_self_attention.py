import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int
from torch import Tensor
import math
import einx
from cs336_basics.rope import Rope
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention
from cs336_basics.linear import Linear

class Multihead_self_attetion(nn.Module):
    def __init__(self, d_model:int, num_heads:int, max_seq_len:int|None=None, theta:float|None=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.d_k = int(d_model/num_heads)
        self.d_v = int(d_model/num_heads)
        self.k_proj = Linear(num_heads*self.d_k, d_model)
        self.v_proj = Linear(num_heads*self.d_v, d_model)
        self.q_proj = Linear(num_heads*self.d_k, d_model)
        self.output_proj = Linear(d_model, num_heads*self.d_v)
        if self.theta is not None and self.max_seq_len is not None:
            self.rope = Rope(self.theta, self.d_k, self.max_seq_len)

    def forward(self, in_features: Float[Tensor, " ... sequence_length d_model"],
                token_positions: Int[Tensor, " ... sequence_length"] | None = None
               ) -> Float[Tensor, " ... sequence_length d_model"]:
                k = einx.dot("(h d_k) d_model, ... seq_len d_model -> ... h seq_len d_k", self.k_proj.weight, in_features, h=self.num_heads)
                v = einx.dot("(h d_v) d_model, ... seq_len d_model -> ... h seq_len d_v", self.v_proj.weight, in_features, h=self.num_heads)
                q = einx.dot("(h d_k) d_model, ... seq_len d_model -> ... h seq_len d_k", self.q_proj.weight, in_features, h=self.num_heads)
                if token_positions is not None and self.theta is not None and self.max_seq_len is not None:
                    token_positions = token_positions.unsqueeze(-2).expand(*token_positions.shape[:-1], self.num_heads, token_positions.shape[-1])
                    q = self.rope.forward(q, token_positions)
                    k = self.rope.forward(k, token_positions)
                seq_len = in_features.size(-2)
                mask = torch.arange(seq_len)[None,:] <= torch.arange(seq_len)[:,None]
                heads = scaled_dot_product_attention(q, k, v, mask)
                return einx.dot("d_model (h d_v), ... h seq_len d_v -> ... seq_len d_model", self.output_proj.weight, heads)