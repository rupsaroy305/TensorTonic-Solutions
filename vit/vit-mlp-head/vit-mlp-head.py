import torch

def classification_head(encoder_output: torch.Tensor,
                        W_head: torch.Tensor) -> torch.Tensor:
    x=encoder_output[:,0,:]
    mean=x.mean(dim=1,keepdim=True)
    var=((x-mean)**2).mean(dim=1,keepdim=True)
    x=(x-mean)/torch.sqrt(var+1e-6)
    logits=x@W_head
    return logits