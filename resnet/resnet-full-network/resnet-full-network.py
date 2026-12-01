import torch

def resnet_forward(
    x: torch.Tensor,
    conv1: torch.Tensor,
    W1_b1: torch.Tensor,
    W2_b1: torch.Tensor,
    W1_b2: torch.Tensor,
    W2_b2: torch.Tensor,
    Ws_b2: torch.Tensor,
    fc: torch.Tensor,
) -> torch.Tensor:
    
    def bn(v):
        mean=v.mean(dim=0,keepdim=True)
        var=v.var(dim=0,unbiased=False,keepdim=True)
        return (v-mean)/torch.sqrt(var+1e-5)
    h0=torch.relu(bn(x@conv1))
    y=torch.relu(bn(h0@W1_b1))
    y=bn(y@W2_b1)
    h1=torch.relu(y+h0)
    y=torch.relu(bn(h1@W1_b2))
    y=bn(y@W2_b2)
    shortcut=bn(h1@Ws_b2)
    h2=torch.relu(y+shortcut)
    return h2@fc