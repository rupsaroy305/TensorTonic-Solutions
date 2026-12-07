import torch

def full_attention_residual(embedding: torch.Tensor, previous_outputs: torch.Tensor, pseudo_query: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    sources=torch.cat([embedding.unsqueeze(0),previous_outputs],dim=0)
    rms=torch.sqrt(torch.mean(sources**2,dim=-1,keepdim=True)+eps)
    normalized_keys=sources/rms
    scores=torch.einsum('d b s w,w->d b s',normalized_keys,pseudo_query)
    attention_weights=torch.softmax(scores,dim=0)
    retrieved_representation=torch.sum(
        attention_weights.unsqueeze(-1)*sources,
        dim=0
    )
    return {
        "retrieved_representation":retrieved_representation,
        "attention_weights":attention_weights
    }