import torch

_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

def mxfp4_expert_linear(latent_tokens: torch.Tensor, packed_weights: torch.Tensor, scale_bytes: torch.Tensor, selected_experts: torch.Tensor, mixture_weights: torch.Tensor, shared_output: torch.Tensor) -> torch.Tensor:
    values=torch.tensor(
        [0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6],
        dtype=latent_tokens.dtype,
        device=latent_tokens.device
    )
    T,I=latent_tokens.shape
    E,O,G,_=packed_weights.shape
    result=shared_output.clone()
    for t in range(T):
        x=latent_tokens[t]
        for k in range(selected_experts.shape[1]):
            e=selected_experts[t,k]
            weights=[]
            for o in range(O):
                row=[]

                for g in range(G):
                    packed=packed_weights[e,o,g].to(torch.int64)
                    low=packed&15
                    high=(packed>>4)&15
                    decoded=torch.stack([low,high],dim=1).reshape(-1)
                    decoded=values[decoded]
                    scale=2.0**(scale_bytes[e,o,g].to(torch.float32)-127)
                    decoded=decoded*scale
                    row.append(decoded)
                weights.append(torch.cat(row))
            W=torch.stack(weights)
            output=W@x
            result[t]+=mixture_weights[t,k]*output
    return result