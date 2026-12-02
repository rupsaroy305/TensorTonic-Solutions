import torch
import math

def vit_encoder_block(x: torch.Tensor, num_heads: int,
                      Wq: torch.Tensor, Wk: torch.Tensor, Wv: torch.Tensor,
                      Wo: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    def layer_norm(v):
        mean=v.mean(dim=-1,keepdim=True)
        var=v.var(dim=-1,unbiased=False,keepdim=True)
        return (v-mean)/torch.sqrt(var+1e-6)
    B,N,D=x.shape
    dh=D//num_heads
    xn=layer_norm(x)
    Q=xn@Wq
    K=xn@Wk
    V=xn@Wv
    heads=[]
    
    for h in range(num_heads):
        start=h*dh
        end=start+dh
        q=Q[:,:,start:end]
        k=K[:,:,start:end]
        v=V[:,:,start:end]
        scores=(q@k.transpose(-2,-1))/math.sqrt(dh)
        attention=torch.softmax(scores,dim=-1)
        heads.append(attention@v)
    attn=torch.cat(heads,dim=-1)
    y=x+attn@Wo
    yn=layer_norm(y)
    u=yn@W1
    gelu=0.5*u*(1+torch.tanh(math.sqrt(2/math.pi)*(u+0.044715*u**3)))
    return y+gelu@W2