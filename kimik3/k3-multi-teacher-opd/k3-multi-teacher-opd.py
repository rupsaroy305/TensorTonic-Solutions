import torch
import torch.nn.functional as F

def multi_teacher_opd_reward(student_logits: torch.Tensor, teacher_logits: torch.Tensor, domain_indices: torch.Tensor, effort_indices: torch.Tensor, sampled_tokens: torch.Tensor, clip_threshold: float) -> dict[str, torch.Tensor]:

    B,S,V=student_logits.shape
    batch_indices=torch.arange(B,device=student_logits.device)
    selected_teacher=teacher_logits[
        domain_indices,
        effort_indices,
        batch_indices
    ]
    student_log_probs=F.log_softmax(student_logits,dim=-1)
    teacher_log_probs=F.log_softmax(selected_teacher,dim=-1)
    student_token_log_probs=student_log_probs.gather(
        -1,sampled_tokens.unsqueeze(-1)
    ).squeeze(-1)
    teacher_token_log_probs=teacher_log_probs.gather(
        -1,sampled_tokens.unsqueeze(-1)
    ).squeeze(-1)
    rewards=(teacher_token_log_probs-student_token_log_probs).detach()
    rewards=torch.clamp(rewards,-clip_threshold,clip_threshold)
    return {
        "rewards":rewards,
        "teacher_token_log_probs":teacher_token_log_probs
    }