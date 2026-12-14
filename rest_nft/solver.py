import math
from dataclasses import dataclass
from typing import List, Optional

import torch
from diffusers.utils.torch_utils import randn_tensor


def run_sampling(v_pred_fn, z, sigma_schedule, solver="flow", deterministic=False, eta=0.7):
    if solver not in ("flow", "dpm2"):
        raise ValueError(f"NFT-REST supports only flow and dpm2, got {solver!r}")
    dtype = z.dtype
    all_latents = [z]
    dpm_state = DPMState(order=2) if solver == "dpm2" else None

    for index in range(len(sigma_schedule) - 1):
        sigma = sigma_schedule[index]
        prediction = v_pred_fn(z.to(dtype), sigma)
        if solver == "flow":
            z, _, _ = flow_grpo_step(
                model_output=prediction.float(),
                latents=z.float(),
                eta=eta if not deterministic else 0,
                sigmas=sigma_schedule,
                index=index,
                prev_sample=None,
            )
        else:
            if not deterministic:
                raise ValueError("DPM2 rollout must be deterministic")
            z, _, _ = dpm_step(
                2,
                model_output=prediction.float(),
                sample=z.float(),
                step_index=index,
                timesteps=sigma_schedule[:-1],
                sigmas=sigma_schedule,
                dpm_state=dpm_state,
            )
        z = z.to(dtype)
        all_latents.append(z)
    return z.to(dtype), all_latents


def flow_grpo_step(
    model_output: torch.Tensor,
    latents: torch.Tensor,
    eta: float,
    sigmas: torch.Tensor,
    index: int,
    prev_sample: torch.Tensor,
    generator: Optional[torch.Generator] = None,
):
    device = model_output.device
    sigma = sigmas[index].to(device)
    sigma_prev = sigmas[index + 1].to(device)
    sigma_max = sigmas[1].item()
    dt = sigma_prev - sigma
    pred_original_sample = latents - sigma * model_output
    std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma))) * eta

    if prev_sample is not None and generator is not None:
        raise ValueError("Cannot pass both generator and prev_sample")
    prev_sample_mean = (
        latents * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )
    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape, generator=generator, device=device, dtype=model_output.dtype
        )
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-dt) * variance_noise

    if eta == 0:
        log_prob = None
    else:
        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2)
            / (2 * ((std_dev_t * torch.sqrt(-dt)) ** 2))
            - torch.log(std_dev_t * torch.sqrt(-dt))
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, pred_original_sample, log_prob


@dataclass
class DPMState:
    order: int
    model_outputs: List[torch.Tensor] = None
    lower_order_nums: int = 0

    def __post_init__(self):
        self.model_outputs = [None] * self.order

    def update(self, model_output: torch.Tensor):
        for index in range(self.order - 1):
            self.model_outputs[index] = self.model_outputs[index + 1]
        self.model_outputs[-1] = model_output

    def update_lower_order(self):
        if self.lower_order_nums < self.order:
            self.lower_order_nums += 1


def dpm_step(order, model_output, sample, step_index, timesteps, sigmas, dpm_state=None):
    lower_order_final = step_index == len(timesteps) - 1
    lower_order_second = (step_index == len(timesteps) - 2) and len(timesteps) < 15
    model_output = convert_model_output(model_output, sample, sigmas, step_index)
    if dpm_state is None:
        raise ValueError("DPM state is required")
    dpm_state.update(model_output)
    sample = sample.to(torch.float32)

    if order == 1 or dpm_state.lower_order_nums < 1 or lower_order_final:
        if step_index == 0 or lower_order_final:
            prev_sample, _, _, _ = ddim_update(
                model_output, sigmas.to(torch.float64), step_index, sample, eta=0.0
            )
        else:
            prev_sample = dpm_solver_first_order_update(
                model_output, sigmas.to(torch.float64), step_index, sample
            )
    elif order == 2 or dpm_state.lower_order_nums < 2 or lower_order_second:
        prev_sample = multistep_dpm_solver_second_order_update(
            dpm_state.model_outputs, sigmas.to(torch.float64), step_index, sample
        )
    else:
        raise AssertionError(f"Unsupported DPM order {order}")
    dpm_state.update_lower_order()
    return prev_sample.to(model_output.dtype), model_output, None


def convert_model_output(model_output, sample, sigmas, step_index):
    return sample - sigmas[step_index] * model_output


def ddim_update(model_output, sigmas, step_index, sample=None, noise=None, eta=1.0):
    t, s = sigmas[step_index + 1], sigmas[step_index]
    std_dev_t = eta * t
    dt_sqrt = torch.sqrt(1.0 - t**2 * (1 - s) ** 2 / (s**2 * (1 - t) ** 2))
    rho_t = std_dev_t * dt_sqrt
    noise_pred = (sample - (1 - s) * model_output) / s
    if noise is None:
        noise = torch.randn_like(model_output)
    prev_mean = (1 - t) * model_output + torch.sqrt(t**2 - rho_t**2) * noise_pred
    x_t = prev_mean + rho_t * noise
    return x_t, prev_mean, std_dev_t, dt_sqrt


def dpm_solver_first_order_update(model_output, sigmas, step_index, sample=None):
    sigma_t, sigma_s = sigmas[step_index + 1], sigmas[step_index]
    alpha_t, sigma_t = _sigma_to_alpha_sigma_t(sigma_t)
    alpha_s, sigma_s = _sigma_to_alpha_sigma_t(sigma_s)
    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s = torch.log(alpha_s) - torch.log(sigma_s)
    h = lambda_t - lambda_s
    return (sigma_t / sigma_s) * sample - (
        alpha_t * (torch.exp(-h) - 1.0)
    ) * model_output


def multistep_dpm_solver_second_order_update(model_output_list, sigmas, step_index, sample=None):
    sigma_t, sigma_s0, sigma_s1 = (
        sigmas[step_index + 1],
        sigmas[step_index],
        sigmas[step_index - 1],
    )
    alpha_t, sigma_t = _sigma_to_alpha_sigma_t(sigma_t)
    alpha_s0, sigma_s0 = _sigma_to_alpha_sigma_t(sigma_s0)
    alpha_s1, sigma_s1 = _sigma_to_alpha_sigma_t(sigma_s1)
    lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
    lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
    lambda_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
    m0, m1 = model_output_list[-1], model_output_list[-2]
    h, h_0 = lambda_t - lambda_s0, lambda_s0 - lambda_s1
    r0 = h_0 / h
    d0, d1 = m0, (1.0 / r0) * (m0 - m1)
    return (
        (sigma_t / sigma_s0) * sample
        - (alpha_t * (torch.exp(-h) - 1.0)) * d0
        - 0.5 * (alpha_t * (torch.exp(-h) - 1.0)) * d1
    )


def _sigma_to_alpha_sigma_t(sigma):
    return 1 - sigma, sigma
