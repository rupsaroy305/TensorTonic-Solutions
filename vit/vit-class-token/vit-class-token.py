import torch

def prepend_class_token(patches: torch.Tensor,
                        cls_token: torch.Tensor) -> torch.Tensor:
    cls_token=cls_token.expand(patches.shape[0],-1,-1)
    return torch.cat([cls_token,patches],dim=1)