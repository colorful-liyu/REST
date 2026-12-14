from typing import Dict, Iterable, Tuple

import torch


def teacher_old_decay(step: int) -> float:
    return min(0.001 * step, 0.5)


def teacher_ema_decay(step: int) -> float:
    return min((1.0 + step) / (10.0 + step), 0.9)


def aligned_student_schedule(
    teacher_timesteps: torch.Tensor,
    teacher_sigmas: torch.Tensor,
    native_student_timesteps: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    teacher_timesteps = teacher_timesteps.detach().float().flatten()
    teacher_sigmas = teacher_sigmas.detach().float().flatten()
    native_student_timesteps = native_student_timesteps.detach().float().flatten()
    if teacher_sigmas.numel() != teacher_timesteps.numel() + 1:
        raise ValueError(
            "teacher_sigmas must have exactly one terminal entry: "
            f"timesteps={teacher_timesteps.numel()} sigmas={teacher_sigmas.numel()}"
        )
    if native_student_timesteps.numel() == 0:
        raise ValueError("native student schedule is empty")
    columns = torch.stack(
        [torch.argmin(torch.abs(teacher_timesteps - target)) for target in native_student_timesteps]
    ).to(torch.long)
    if torch.unique(columns).numel() != columns.numel():
        raise ValueError(
            "Teacher-to-student timestep snapping produced duplicate teacher columns: "
            f"targets={native_student_timesteps.tolist()} columns={columns.tolist()}"
        )
    if columns.numel() > 1 and not bool(torch.all(columns[1:] > columns[:-1])):
        raise ValueError(f"Aligned teacher columns are not strictly increasing: {columns.tolist()}")

    matched_timesteps = teacher_timesteps[columns]
    if matched_timesteps.numel() > 1 and not bool(
        torch.all(matched_timesteps[1:] < matched_timesteps[:-1])
    ):
        raise ValueError(
            f"Aligned timesteps are not strictly decreasing: {matched_timesteps.tolist()}"
        )
    start_sigmas = teacher_sigmas[columns]
    end_columns = torch.cat(
        [columns[1:], torch.tensor([teacher_timesteps.numel()], device=columns.device)]
    )
    end_sigmas = teacher_sigmas[end_columns]
    widths = end_sigmas - start_sigmas
    if not bool(torch.all(widths < 0)):
        raise ValueError(
            f"Aligned sigma intervals must be strictly decreasing: {widths.tolist()}"
        )
    return {
        "columns": columns,
        "matched_timesteps": matched_timesteps,
        "start_sigmas": start_sigmas,
        "end_columns": end_columns,
        "end_sigmas": end_sigmas,
        "widths": widths,
        "native_student_timesteps": native_student_timesteps,
    }


def nft_teacher_loss(
    x0: torch.Tensor,
    xt: torch.Tensor,
    sigma: torch.Tensor,
    forward_prediction: torch.Tensor,
    old_prediction: torch.Tensor,
    reference_prediction: torch.Tensor,
    advantages: torch.Tensor,
    interpolation_beta: float = 1.0,
    advantage_clip: float = 5.0,
    kl_to_base: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if interpolation_beta <= 0:
        raise ValueError("interpolation_beta must be positive")
    # Keep sigmas in fp32.
    sigma_expanded = sigma.reshape(-1, *([1] * (x0.ndim - 1)))
    advantage = advantages.reshape(-1).clamp(-advantage_clip, advantage_clip)
    reward_weight = ((advantage / advantage_clip) / 2.0 + 0.5).clamp(0, 1)

    old_detached = old_prediction.detach()
    positive_prediction = (
        interpolation_beta * forward_prediction
        + (1.0 - interpolation_beta) * old_detached
    )
    negative_prediction = (
        (1.0 + interpolation_beta) * old_detached
        - interpolation_beta * forward_prediction
    )
    reduce_dims = tuple(range(1, x0.ndim))

    x0_prediction = xt - sigma_expanded * positive_prediction
    with torch.no_grad():
        positive_weight = (
            torch.abs(x0_prediction.double() - x0.double())
            .mean(dim=reduce_dims, keepdim=True)
            .clamp(min=1e-5)
        )
    positive_loss = ((x0_prediction - x0) ** 2 / positive_weight).mean(dim=reduce_dims)

    negative_x0_prediction = xt - sigma_expanded * negative_prediction
    with torch.no_grad():
        negative_weight = (
            torch.abs(negative_x0_prediction.double() - x0.double())
            .mean(dim=reduce_dims, keepdim=True)
            .clamp(min=1e-5)
        )
    negative_loss = ((negative_x0_prediction - x0) ** 2 / negative_weight).mean(dim=reduce_dims)

    unweighted_policy = (
        reward_weight * positive_loss / interpolation_beta
        + (1.0 - reward_weight) * negative_loss / interpolation_beta
    )
    policy_loss = (unweighted_policy * advantage_clip).mean()
    base_kl = ((forward_prediction - reference_prediction) ** 2).mean(dim=reduce_dims).mean()
    total = policy_loss + kl_to_base * base_kl
    metrics = {
        "teacher_loss": total.detach(),
        "teacher_policy_loss": policy_loss.detach(),
        "teacher_base_kl": base_kl.detach(),
        "teacher_positive_loss": positive_loss.mean().detach(),
        "teacher_negative_loss": negative_loss.mean().detach(),
        "teacher_old_deviation": ((forward_prediction - old_prediction) ** 2).mean().detach(),
    }
    return total, metrics


def awm_student_loss(
    student_prediction: torch.Tensor,
    student_old_prediction: torch.Tensor,
    start_latent: torch.Tensor,
    end_latent: torch.Tensor,
    sigma_start: torch.Tensor,
    sigma_end: torch.Tensor,
    advantages: torch.Tensor,
    reward_multiplier: float = 1.0,
    advantage_clip: float = 1.0,
    advantage_shift: float = 0.5,
    kl_to_old: float = 0.2,
    kl_to_teacher: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    # Keep sigma differences in fp32.
    dt = sigma_end.float() - sigma_start.float()
    if dt.ndim == 0:
        dt = dt.expand(start_latent.shape[0])
    if bool(torch.any(dt == 0)):
        raise ValueError("Student interval has zero sigma width")
    dt_expanded = dt.reshape(-1, *([1] * (start_latent.ndim - 1)))
    teacher_velocity = ((end_latent - start_latent) / dt_expanded).to(start_latent.dtype)

    clipped = advantages.reshape(-1).clamp(-advantage_clip, advantage_clip)
    scaled_advantage = reward_multiplier * (clipped / advantage_clip + advantage_shift)
    per_sample = ((student_prediction - teacher_velocity.detach()) ** 2).mean(
        dim=tuple(range(1, student_prediction.ndim))
    )
    awm = (per_sample * scaled_advantage).mean()
    kl_teacher = ((student_prediction - teacher_velocity) ** 2).mean()
    kl_old = ((student_prediction - student_old_prediction) ** 2).mean()
    total = awm + kl_to_teacher * kl_teacher + kl_to_old * kl_old
    metrics = {
        "student_loss": total.detach(),
        "student_awm_loss": awm.detach(),
        "student_kl_teacher": kl_teacher.detach(),
        "student_kl_old": kl_old.detach(),
        "student_teacher_residual": per_sample.mean().detach(),
        "student_weight_mean": scaled_advantage.mean().detach(),
    }
    return total, metrics


def update_ema_(source: Iterable[torch.nn.Parameter], target: Iterable[torch.nn.Parameter], decay: float):
    with torch.no_grad():
        for source_param, target_param in zip(source, target, strict=True):
            target_param.data.mul_(decay).add_(source_param.detach().data, alpha=1.0 - decay)
