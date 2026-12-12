import torch

def stable_latent_moe(tokens: torch.Tensor, latent_down_projection: torch.Tensor, latent_up_projection: torch.Tensor, router_projection: torch.Tensor, current_bias: torch.Tensor, routed_gate_weights: torch.Tensor, routed_up_weights: torch.Tensor, routed_down_weights: torch.Tensor, shared_gate_weights: torch.Tensor, shared_up_weights: torch.Tensor, shared_down_weights: torch.Tensor, selected_count: int, eps: float = 1e-6, gate_cap: float = 4.0, up_cap: float = 25.0) -> dict[str, torch.Tensor]:
    def situ_glu(x,gate_w,up_w,down_w):
        g=x@gate_w.T
        u=x@up_w.T
        gate=gate_cap*torch.tanh(g/gate_cap)*torch.sigmoid(g)
        up=up_cap*torch.tanh(u/up_cap)
        return (gate*up)@down_w.T

    scores=torch.sigmoid(tokens@router_projection.T)
    biased_scores=scores+current_bias
    selected_experts=torch.topk(biased_scores,selected_count,dim=-1).indices
    selected_scores=torch.gather(scores,1,selected_experts)
    mixture_weights=selected_scores/selected_scores.sum(dim=1,keepdim=True)
    latent=tokens@latent_down_projection.T
    latent_routed_aggregate=torch.zeros_like(latent)
    for i in range(selected_count):
        indices=selected_experts[:,i]
        weights=mixture_weights[:,i:i+1]
        gate_w=routed_gate_weights[indices]
        up_w=routed_up_weights[indices]
        down_w=routed_down_weights[indices]
        gate=torch.einsum("bd,bdh->bh",latent,gate_w.transpose(1,2))
        up=torch.einsum("bd,bdh->bh",latent,up_w.transpose(1,2))
        activation=gate_cap*torch.tanh(gate/gate_cap)*torch.sigmoid(gate)
        activation=activation*(up_cap*torch.tanh(up/up_cap))
        expert_output=torch.einsum("bh,bhd->bd",activation,down_w.transpose(1,2))
        latent_routed_aggregate+=weights*expert_output

    rms=latent_routed_aggregate*torch.rsqrt(
        latent_routed_aggregate.square().mean(dim=-1,keepdim=True)+eps
    )
    routed_output=rms@latent_up_projection.T
    shared1=situ_glu(tokens,shared_gate_weights[0],shared_up_weights[0],shared_down_weights[0])
    shared2=situ_glu(tokens,shared_gate_weights[1],shared_up_weights[1],shared_down_weights[1])
    output=shared1+shared2+routed_output
    return {
        "output":output,
        "selected_experts":selected_experts,
        "mixture_weights":mixture_weights,
        "latent_routed_aggregate":latent_routed_aggregate
    }