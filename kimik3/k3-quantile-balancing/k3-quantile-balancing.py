import torch

def quantile_balancing(router_scores: torch.Tensor, current_bias: torch.Tensor, selected_count: int) -> dict[str, torch.Tensor]:
    m,n=router_scores.shape
    k=selected_count
    q=m*k//n
    biased_scores=router_scores+current_bias
    selected_experts=torch.topk(biased_scores,k+1,dim=1).indices
    selected_experts=selected_experts[:,:k]
    selected_scores=torch.gather(router_scores,1,selected_experts)
    mixture_weights=selected_scores/selected_scores.sum(dim=1,keepdim=True)
    expert_loads=torch.bincount(selected_experts.reshape(-1),minlength=n)
    cutoff=torch.topk(biased_scores,k+1,dim=1).values[:,-1]
    margins=router_scores-cutoff.unsqueeze(1)
    quantiles=torch.topk(margins,q+1,dim=0).values[-1]
    next_bias=-quantiles
    next_bias=next_bias-next_bias.mean()
    return {
        "selected_experts":selected_experts,
        "mixture_weights":mixture_weights,
        "expert_loads":expert_loads,
        "next_bias":next_bias
    }