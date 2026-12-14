from dataclasses import dataclass
from typing import Optional

import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps

from .solver import run_sampling


@dataclass
class SamplingOutput:
    images: Optional[torch.Tensor]
    trajectory: torch.Tensor
    scheduler_timesteps: torch.Tensor
    model_timesteps: torch.Tensor
    sigmas: torch.Tensor


def prepare_initial_latents(pipe, batch_size, resolution, dtype, device, generator=None):
    return pipe.prepare_latents(
        batch_size,
        pipe.transformer.config.in_channels,
        resolution,
        resolution,
        dtype,
        device,
        generator,
        None,
    )


def _decode(pipe, latents):
    latents = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    decoded = pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pt").float()


@torch.no_grad()
def sample_sd3(
    pipe,
    prompt_embeds,
    pooled_prompt_embeds,
    num_inference_steps,
    resolution,
    solver="dpm2",
    deterministic=True,
    noise_level=0.7,
    guidance_scale=1.0,
    negative_prompt_embeds=None,
    negative_pooled_prompt_embeds=None,
    generator=None,
    initial_latents=None,
    decode=True,
):
    device = pipe._execution_device
    batch_size = prompt_embeds.shape[0]
    do_cfg = guidance_scale > 1.0
    if do_cfg and (negative_prompt_embeds is None or negative_pooled_prompt_embeds is None):
        raise ValueError("Negative embeddings are required when guidance_scale > 1")

    if do_cfg:
        model_prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        model_pooled_embeds = torch.cat(
            [negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0
        )
    else:
        model_prompt_embeds = prompt_embeds
        model_pooled_embeds = pooled_prompt_embeds

    if initial_latents is None:
        latents = prepare_initial_latents(
            pipe, batch_size, resolution, prompt_embeds.dtype, device, generator
        )
    else:
        expected = (batch_size, pipe.transformer.config.in_channels, resolution // 8, resolution // 8)
        if tuple(initial_latents.shape) != expected:
            raise ValueError(f"Initial latent shape {tuple(initial_latents.shape)} != {expected}")
        latents = initial_latents.to(device=device, dtype=prompt_embeds.dtype).clone()

    scheduler_timesteps, _ = retrieve_timesteps(
        pipe.scheduler, num_inference_steps, device, sigmas=None
    )
    sigmas = pipe.scheduler.sigmas.float().to(device)
    model_timesteps = (sigmas[:-1] * 1000).to(torch.long)

    def velocity_fn(current_latents, sigma):
        model_input = torch.cat([current_latents] * 2) if do_cfg else current_latents
        timesteps = torch.full(
            [model_input.shape[0]], sigma * 1000, device=device, dtype=torch.long
        )
        prediction = pipe.transformer(
            hidden_states=model_input,
            timestep=timesteps,
            encoder_hidden_states=model_prompt_embeds,
            pooled_projections=model_pooled_embeds,
            return_dict=False,
        )[0]
        if do_cfg:
            uncond, cond = prediction.chunk(2)
            prediction = uncond + guidance_scale * (cond - uncond)
        return prediction.to(prompt_embeds.dtype)

    final_latents, trajectory_list = run_sampling(
        velocity_fn,
        latents,
        sigmas,
        solver=solver,
        deterministic=deterministic,
        eta=noise_level,
    )
    images = _decode(pipe, final_latents) if decode else None
    return SamplingOutput(
        images=images,
        trajectory=torch.stack(trajectory_list, dim=1),
        scheduler_timesteps=scheduler_timesteps.detach().clone(),
        model_timesteps=model_timesteps.detach().clone(),
        sigmas=sigmas.detach().clone(),
    )


@torch.no_grad()
def sample_student_euler(
    pipe,
    prompt_embeds,
    pooled_prompt_embeds,
    model_timesteps,
    start_sigmas,
    end_sigmas,
    resolution,
    initial_latents=None,
    generator=None,
):
    device = pipe._execution_device
    batch_size = prompt_embeds.shape[0]
    if initial_latents is None:
        latents = prepare_initial_latents(
            pipe, batch_size, resolution, prompt_embeds.dtype, device, generator
        )
    else:
        latents = initial_latents.to(device=device, dtype=prompt_embeds.dtype).clone()
    model_timesteps = model_timesteps.to(device)
    start_sigmas = start_sigmas.float().to(device)
    end_sigmas = end_sigmas.float().to(device)
    if not (len(model_timesteps) == len(start_sigmas) == len(end_sigmas)):
        raise ValueError("Student timestep and sigma vectors have different lengths")

    trajectory = [latents]
    for timestep, sigma_start, sigma_end in zip(
        model_timesteps, start_sigmas, end_sigmas, strict=True
    ):
        timestep_batch = timestep.expand(batch_size)
        velocity = pipe.transformer(
            hidden_states=latents,
            timestep=timestep_batch,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            return_dict=False,
        )[0]
        latents = (
            latents.float() + (sigma_end - sigma_start) * velocity.float()
        ).to(prompt_embeds.dtype)
        trajectory.append(latents)
    return _decode(pipe, latents), torch.stack(trajectory, dim=1)
