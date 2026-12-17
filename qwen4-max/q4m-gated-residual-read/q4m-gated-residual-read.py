import torch
import torch.nn.functional as F

def gated_residual_read(branches: torch.Tensor, norm_weight: torch.Tensor, down_weight: torch.Tensor, up_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B,S,nr,d=branches.shape
    rms=torch.sqrt(branches.square().mean(dim=-1,keepdim=True)+1e-6)
    normalized=branches/rms
    normalized=normalized*(1+norm_weight)
    flat=normalized.reshape(B,S,nr*d)
    hidden=F.linear(flat/nr,down_weight)
    hidden=F.silu(hidden)
    gates=F.linear(hidden,up_weight)
    gates=torch.sigmoid(gates)
    gates=gates.reshape(B,S,nr,d)
    x=(gates*normalized).sum(dim=2)/nr
    return x,gates