from typing import Dict, Tuple

import torch


def shift_raw_sigmas(raw_sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    raw = raw_sigmas.float()
    return shift * raw / (1.0 + (shift - 1.0) * raw)


def sample_dmd_timesteps(
    batch_size: int,
    min_step: float,
    max_step: float,
    device: torch.device,
    *,
    sampling: str = "logit_normal",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    use_shifted_sigma_table: bool = True,
    scheduler_shift: float = 3.0,
    generator=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if max_step <= min_step:
        raise ValueError("max_step must be greater than min_step")
    if sampling == "logit_normal":
        if logit_std <= 0:
            raise ValueError("logit_std must be positive")
        z = torch.randn(batch_size, device=device, generator=generator)
        unit = torch.sigmoid(z * logit_std + logit_mean)
        span = max_step - min_step + 1.0
        raw_timesteps = (unit * span).floor().clamp(0, span - 1.0) + min_step
    elif sampling == "uniform":
        raw_timesteps = torch.empty(batch_size, device=device).uniform_(
            min_step, max_step, generator=generator
        )
    else:
        raise ValueError(f"Unsupported DMD timestep sampling: {sampling}")

    raw_sigmas = raw_timesteps / 1000.0
    sigmas = (
        shift_raw_sigmas(raw_sigmas, scheduler_shift)
        if use_shifted_sigma_table
        else raw_sigmas
    )
    model_timesteps = sigmas * 1000.0 if use_shifted_sigma_table else raw_timesteps
    return model_timesteps, sigmas.reshape(batch_size, 1, 1, 1), raw_timesteps


def align_source_timestep(
    teacher_model_timesteps: torch.Tensor, target_timestep: float
) -> Tuple[int, torch.Tensor]:
    values = teacher_model_timesteps.detach().float().flatten()
    if values.numel() == 0:
        raise ValueError("teacher timestep schedule is empty")
    column = int((values - float(target_timestep)).abs().argmin().item())
    return column, values[column]


def dmd_distribution_matching_loss(
    x0_gen: torch.Tensor,
    pred_real_x0: torch.Tensor,
    pred_fake_x0: torch.Tensor,
    *,
    gradient_normalization: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    with torch.no_grad():
        p_real = x0_gen.detach().float() - pred_real_x0.detach().float()
        p_fake = x0_gen.detach().float() - pred_fake_x0.detach().float()
        gradient = p_real - p_fake
        if gradient_normalization:
            gradient = gradient / (
                p_real.abs().mean(dim=tuple(range(1, p_real.ndim)), keepdim=True) + 1e-6
            )
        gradient = torch.nan_to_num(gradient)
    target = (x0_gen.float() - gradient).detach()
    per_sample = 0.5 * (x0_gen.float() - target).square().flatten(1).mean(dim=1)
    loss = per_sample.mean()
    return loss, {
        "student_dmd_generator_loss": loss.detach(),
        "student_dmd_gradient_norm": torch.linalg.vector_norm(gradient).detach(),
        "student_dmd_real_x0_norm": pred_real_x0.float().square().mean().detach(),
        "student_dmd_fake_x0_norm": pred_fake_x0.float().square().mean().detach(),
    }


def select_source_columns(schedule, batch_size, device, *, random_per_sample, fixed_column, generator=None):
    if not random_per_sample:
        return fixed_column
    columns = torch.as_tensor(schedule["dmd_target_columns"], device=device, dtype=torch.long)
    if columns.numel() != 4 or torch.unique(columns).numel() != 4:
        raise ValueError("Trandom4 requires four distinct aligned Teacher columns")
    positions = torch.randint(0, 4, (batch_size,), device=device, generator=generator)
    return columns[positions]
