import torch

def kda_recurrence(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, decay_logits: torch.Tensor, write_strength: torch.Tensor, output_gate_logits: torch.Tensor, output_projection: torch.Tensor, initial_state: torch.Tensor, g_min: float = -5.0, eps: float = 1e-6) -> dict[str, torch.Tensor]:

    B,S,H,Dk=query.shape
    Dv=value.shape[-1]
    state=initial_state.clone()
    outputs=[]
    for t in range(S):
        q=query[:,t]
        k=key[:,t]
        v=value[:,t]
        z=decay_logits[:,t]
        beta=write_strength[:,t]
        gate=torch.sigmoid(output_gate_logits[:,t])
        alpha=torch.exp(g_min*torch.sigmoid(z))
        state=alpha.unsqueeze(-1)*state
        k_col=k.unsqueeze(-1)
        k_row=k.unsqueeze(-2)
        kk=k_col@k_row
        kv=k_col@v.unsqueeze(-2)

        state=state-beta.unsqueeze(-1)*kk@state
        state=state+beta.unsqueeze(-1)*kv
        read=(state.transpose(-2,-1)@q.unsqueeze(-1)).squeeze(-1)
        rms=torch.sqrt(torch.mean(read**2,dim=-1,keepdim=True)+eps)
        read=read/rms
        read=read*gate
        outputs.append(read)

    outputs=torch.stack(outputs,dim=1)
    outputs=outputs.reshape(B,S,H*Dv)
    outputs=outputs@output_projection.T
    return {
        "outputs":outputs,
        "final_state":state
    }