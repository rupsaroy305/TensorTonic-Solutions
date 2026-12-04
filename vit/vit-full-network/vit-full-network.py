import math
import torch

def vit_forward(image: torch.Tensor, patch_size: int, num_heads: int,
                W_patch: torch.Tensor, patch_bias: torch.Tensor,
                cls_token: torch.Tensor, pos_embed: torch.Tensor,
                encoder_weights: list, W_head: torch.Tensor) -> torch.Tensor:
    
    def layer_norm(v):
        mean=v.mean(dim=-1,keepdim=True)
        var=v.var(dim=-1,unbiased=False,keepdim=True)
        return (v-mean)/torch.sqrt(var+1e-6)
    B,H,W,C=image.shape
    P=patch_size
    patches=image[:,:H//P*P,:W//P*P,:]
    patches=patches.reshape(B,H//P,P,W//P,P,C)
    patches=patches.permute(0,1,3,2,4,5)
    patches=patches.reshape(B,-1,P*P*C)
    x=patches@W_patch+patch_bias
    cls=cls_token.expand(B,-1,-1)
    x=torch.cat([cls,x],dim=1)
    x=x+pos_embed
    for weights in encoder_weights:
        xn=layer_norm(x)
        Q=xn@weights["Wq"]
        K=xn@weights["Wk"]
        V=xn@weights["Wv"]
        D=x.shape[-1]
        dh=D//num_heads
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
        y=x+attn@weights["Wo"]
        yn=layer_norm(y)
        u=yn@weights["W1"]
        gelu=0.5*u*(1+torch.tanh(math.sqrt(2/math.pi)*(u+0.044715*u**3)))
        x=y+gelu@weights["W2"]
    cls_output=layer_norm(x[:,0,:])
    return cls_output@W_head