import math
import torch

def gated_mla(hidden_states: torch.Tensor, query_projection: torch.Tensor, latent_down_projection: torch.Tensor, key_up_projection: torch.Tensor, value_up_projection: torch.Tensor, output_gate_projection: torch.Tensor, output_projection: torch.Tensor, num_heads: int, causal: bool = True) -> dict[str, torch.Tensor]:
    B,S,D=hidden_states.shape
    Dh=D//num_heads
    Q=hidden_states@query_projection.T
    latent_cache=hidden_states@latent_down_projection.T
    K=latent_cache@key_up_projection.T
    V=latent_cache@value_up_projection.T
    Q=Q.reshape(B,S,num_heads,Dh).transpose(1,2)
    K=K.reshape(B,S,num_heads,Dh).transpose(1,2)
    V=V.reshape(B,S,num_heads,Dh).transpose(1,2)

    scores=(Q@K.transpose(-2,-1))/math.sqrt(Dh)

    if causal:
        mask=torch.triu(torch.ones(S,S,device=hidden_states.device,dtype=torch.bool),diagonal=1)
        scores=scores.masked_fill(mask,-torch.inf)

    attention=torch.softmax(scores,dim=-1)
    context=attention@V
    context=context.transpose(1,2).reshape(B,S,D)
    gate=torch.sigmoid(hidden_states@output_gate_projection.T)
    output=(gate*context)@output_projection.T
    return {
        "output":output,
        "latent_cache":latent_cache
    }