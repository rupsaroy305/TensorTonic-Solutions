import torch

def ngram_hash_ids(token_ids: torch.Tensor, pad_id: int, multipliers: torch.Tensor, prime_sizes: list[list[int]]) -> torch.Tensor:
    B,T=token_ids.shape
    N=len(multipliers)
    multipliers=multipliers.to(device=token_ids.device,dtype=torch.int64)
    results=[]
    for order in range(2,N+1):
        mix=torch.zeros_like(token_ids,dtype=torch.int64)
        for offset in range(order):
            shifted=torch.full_like(token_ids,pad_id)
            if offset==0:
                shifted=token_ids
            else:
                shifted[:,offset:]=token_ids[:,:T-offset]
            scaled=shifted*multipliers[offset]
            mix=torch.bitwise_xor(mix,scaled)
        for prime in prime_sizes[order-2]:
            results.append(torch.remainder(mix,prime))
    return torch.stack(results,dim=-1)