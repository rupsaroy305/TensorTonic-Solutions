import torch

def add_position_embedding(patches: torch.Tensor,
                           pos_embed: torch.Tensor) -> torch.Tensor:
        return patches+pos_embed