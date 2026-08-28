from jaxtyping import Bool, Float, Int
from torch import Tensor
import torch.nn as nn
from cs336_basics.transformer_block import Transformer_block
from cs336_basics.rmsnorm import Rmsnorm
from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear

class Transformer_lm(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
    ):
        super().__init__()
        self.layers = nn.ModuleList([Transformer_block(d_model, num_heads, d_ff, context_length, rope_theta) for _ in range(num_layers)])
        self.ln_final = Rmsnorm(d_model)
        self.token_embeddings = Embedding(vocab_size, d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings.forward(in_indices)
        for t in self.layers:
            x = t.forward(x)
        x = self.ln_final.forward(x)
        return self.lm_head.forward(x)