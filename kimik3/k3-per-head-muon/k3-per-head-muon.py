import torch

def per_head_muon(parameter: torch.Tensor, gradient: torch.Tensor, previous_momentum: torch.Tensor, num_heads: int, momentum_coefficient: float, learning_rate: float) -> dict[str, torch.Tensor]:
    momentum=momentum_coefficient*previous_momentum+gradient
    rows=parameter.shape[0]
    head_size=rows//num_heads
    updates=[]
    for h in range(num_heads):
        start=h*head_size
        end=start+head_size
        head_momentum=momentum[start:end,:]
        U,S,Vh=torch.linalg.svd(head_momentum,full_matrices=False)
        orthogonal=U@Vh
        updates.append(orthogonal)
    orthogonalized_update=torch.cat(updates,dim=0)
    updated_parameter=parameter-learning_rate*orthogonalized_update
    return {
        "updated_parameter":updated_parameter,
        "updated_momentum":momentum,
        "orthogonalized_update":orthogonalized_update
    }