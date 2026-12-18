import torch

def normalize_branches(branches: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return branches*torch.rsqrt(branches.pow(2).mean(dim=-1,keepdim=True)+eps)*(1+norm_weight)

def gated_residual_write(branches: torch.Tensor, norm_weight: torch.Tensor, write_weight: torch.Tensor, sublayer_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B,S,nr,d=branches.shape
    normalized=normalize_branches(branches,norm_weight)
    flat=normalized.reshape(B,S,nr*d)
    scales=2*torch.sigmoid((flat@write_weight.T)/nr)
    updated=branches+scales.unsqueeze(-1)*sublayer_output.unsqueeze(2)
    return updated,scales