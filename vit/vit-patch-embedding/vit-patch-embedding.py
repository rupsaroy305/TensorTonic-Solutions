import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    B,H,W,C=image.shape
    P=patch_size
    patches=image[:,:H//P*P,:W//P*P,:]
    patches=patches.reshape(B,H//P,P,W//P,P,C)
    patches=patches.permute(0,1,3,2,4,5)
    patches=patches.reshape(B,-1,P*P*C)
    return patches@W_proj+bias