import einx
import math
from cs336_basics.softmax import softmax
from jaxtyping import Bool, Float, Int
from torch import Tensor

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = K.size(-1)
    qkt = einx.dot("... seq_len_n d_k, ... seq_len_m d_k -> ... seq_len_n seq_len_m", Q, K)
    qktd = qkt / math.sqrt(d_k)
    qktdm = qktd if mask is None else qktd.masked_fill(~mask, float('-inf'))
    return softmax(qktdm, dim=-1) @ V