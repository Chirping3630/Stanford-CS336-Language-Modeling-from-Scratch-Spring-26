from jaxtyping import Bool, Float, Int
from torch import Tensor
import torch
import torch.nn as nn
from cs336_basics.rmsnorm import Rmsnorm
from cs336_basics.rope import Rope
from cs336_basics.multihead_self_attention import Multihead_self_attetion
from cs336_basics.positionwise_feedforward import Positionwise_feedforward

class Transformer_block(nn.Module):
    def __init__(self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float
    ):
        super().__init__()
        self.ln1 = Rmsnorm(d_model)
        self.ln2 = Rmsnorm(d_model)
        self.attn = Multihead_self_attetion(d_model, num_heads, max_seq_len, theta)
        self.ffn = Positionwise_feedforward(d_model, d_ff)

    def forward(self, 
        in_features: Float[Tensor, " batch sequence_length d_model"],
    ) -> Float[Tensor, " batch sequence_length d_model"]:
        sequence_length = in_features.size(-2)
        token_positions = torch.arange(sequence_length)
        token_positions = token_positions.expand(in_features.shape[:-1])
        x = self.ln1.forward(in_features)
        x = self.attn.forward(x, token_positions)
        in_features = in_features + x
        x = self.ln2.forward(in_features)
        x = self.ffn.forward(x)
        in_features = in_features + x
        return in_features