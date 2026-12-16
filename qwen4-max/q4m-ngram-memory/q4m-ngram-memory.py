import math
import torch
import torch.nn.functional as F

def ngram_memory_inject(hash_ids: torch.Tensor, embedding_table: torch.Tensor, prime_sizes: list[int], hidden_states: torch.Tensor, key_proj: torch.Tensor, value_proj: torch.Tensor, query_norm_weight: torch.Tensor, key_norm_weight: torch.Tensor, conv_norm_weight: torch.Tensor, conv_weight: torch.Tensor, dilation: int) -> torch.Tensor:

    B,T,J=hash_ids.shape
    _,_,nr,d=hidden_states.shape
    dh=embedding_table.shape[1]
    eps=torch.finfo(hidden_states.dtype).eps
    offsets=[]
    total=0
    for size in prime_sizes:
        offsets.append(total)
        total+=size
    memory=[]
    for j in range(J):
        indices=hash_ids[:,:,j]+offsets[j]
        memory.append(embedding_table[indices])
    e=torch.cat(memory,dim=-1)
    v=e@value_proj.T
    gated_values=[]
    for m in range(nr):
        h=hidden_states[:,:,m,:]
        k=e@key_proj[m].T
        q_norm=h*torch.rsqrt(h.square().mean(dim=-1,keepdim=True)+eps)
        q_norm=q_norm*query_norm_weight[m]
        k_norm=k*torch.rsqrt(k.square().mean(dim=-1,keepdim=True)+eps)
        k_norm=k_norm*key_norm_weight[m]

        gate=torch.sigmoid((q_norm*k_norm).sum(dim=-1,keepdim=True)/torch.sqrt(torch.tensor(d,dtype=hidden_states.dtype,device=hidden_states.device)))

        gated_values.append(gate*v)
    gated=torch.stack(gated_values,dim=2)
    conv_input=gated*torch.rsqrt(
        gated.square().mean(dim=-1,keepdim=True)+1e-5
    )
    conv_input=conv_input*conv_norm_weight

    conv_input=conv_input.reshape(B,T,nr*d)

    W=conv_weight.shape[1]
    conv_output=torch.zeros_like(conv_input)

    for i in range(W):
        offset=(W-1-i)*dilation
        if offset==0:
            conv_output+=conv_input*conv_weight[:,i]
        elif offset<T:
            conv_output[:,offset:]+=conv_input[:,:T-offset]*conv_weight[:,i]
    y=F.silu(conv_output).reshape(B,T,nr,d)+gated
    return hidden_states+y