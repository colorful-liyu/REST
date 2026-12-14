import logging
import torch
logger = logging.getLogger(__name__)


def _set_teacher_rollout_timesteps(scheduler, num_inference_steps, device, config=None):
    scheduler.set_timesteps(num_inference_steps, device=device)
    return scheduler.timesteps

def compute_student_columns(scheduler, num_student_steps, teacher_timesteps_1d,
                            student_timesteps=None):
    if student_timesteps is not None and len(student_timesteps) > 0:
        student_ts = torch.tensor(student_timesteps, dtype=torch.float32,
                                  device=teacher_timesteps_1d.device)
    else:
        scheduler.set_timesteps(num_student_steps)
        student_ts = scheduler.timesteps.to(teacher_timesteps_1d.device)

    cols = []
    for st in student_ts:
        diffs = (teacher_timesteps_1d.float() - st.float()).abs()
        cols.append(diffs.argmin().item())

    pairs = []
    for i in range(len(cols)):
        col_i = cols[i]
        col_next = cols[i + 1] if i + 1 < len(cols) else len(teacher_timesteps_1d)
        pairs.append((col_i, col_next))
    return pairs

def align_dmd_timesteps_to_teacher(teacher_timesteps, target_timesteps):
    targets = torch.as_tensor(
        target_timesteps, device=teacher_timesteps.device, dtype=torch.float32,
    ).flatten()
    teacher_timesteps = teacher_timesteps.float().flatten()
    columns = [int((teacher_timesteps - target).abs().argmin().item()) for target in targets]
    if len(set(columns)) != len(columns):
        raise ValueError(
            f"DMD trajectory targets {targets.tolist()} map to duplicate teacher columns {columns}; "
            f"increase num_train_inference_steps or choose distinct targets"
        )
    aligned = teacher_timesteps[torch.tensor(columns, device=teacher_timesteps.device)]
    if not torch.all(aligned[:-1] > aligned[1:]):
        raise ValueError(f"Aligned DMD timesteps must be strictly descending, got {aligned.tolist()}")
    return columns, aligned

def sample_with_trajectory(pipe, prompt_embeds, neg_embeds, pooled_embeds, neg_pooled,
                           num_inference_steps, guidance_scale, resolution, accelerator,
                           generator=None, config=None):
    device = pipe.device
    dtype = pipe.transformer.dtype
    scheduler = pipe.scheduler

    if config is None:
        scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = scheduler.timesteps
    else:
        timesteps = _set_teacher_rollout_timesteps(scheduler, num_inference_steps, device, config)
    sigmas = scheduler.sigmas.to(device=device, dtype=torch.float32)
    if len(sigmas) != len(timesteps) + 1:
        raise ValueError(
            f"scheduler.sigmas must have len(timesteps)+1, got sigmas={len(sigmas)} timesteps={len(timesteps)}"
        )

    batch_size = prompt_embeds.shape[0]
    num_channels = pipe.transformer.config.in_channels
    latent_h = resolution // 8
    shape = (batch_size, num_channels, latent_h, latent_h)
    latents = torch.randn(shape, device=device, dtype=dtype, generator=generator)

    do_cfg = guidance_scale > 1.0
    if do_cfg:
        all_embeds = torch.cat([neg_embeds.expand(batch_size, -1, -1), prompt_embeds], dim=0)
        all_pooled = torch.cat([neg_pooled.expand(batch_size, -1), pooled_embeds], dim=0)
    else:
        all_embeds = prompt_embeds
        all_pooled = pooled_embeds

    traj_latents = [latents.detach().clone()]
    traj_ts = []


    for step_idx, t in enumerate(timesteps):
        if do_cfg:
            model_input = torch.cat([latents, latents], dim=0)
        else:
            model_input = latents

        with accelerator.autocast():
            noise_pred = pipe.transformer(
                hidden_states=model_input,
                timestep=t.expand(batch_size if not do_cfg else batch_size * 2),
                encoder_hidden_states=all_embeds,
                pooled_projections=all_pooled,
                return_dict=False,
            )[0].float()

        if do_cfg:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        sigma_i = sigmas[step_idx]
        sigma_next = sigmas[step_idx + 1]
        dt = sigma_next - sigma_i
        latents = (latents.float() + dt * noise_pred.float()).to(dtype)

        traj_latents.append(latents.detach().clone())
        traj_ts.append(t)

    traj_latents = torch.stack(traj_latents, dim=1)
    traj_timesteps = torch.stack(traj_ts)

    return latents, traj_latents, traj_timesteps

def sample_timesteps(scheduler, config, num_samples, num_targets_per_sample, device, generator=None):
    scheduler.set_timesteps(1000, device=device)
    weights = 1.0 - torch.arange(1000, device=device, dtype=torch.float32) / 1000
    indices = torch.multinomial(weights / weights.sum(), num_samples * num_targets_per_sample,
                                replacement=True, generator=generator)
    return scheduler.timesteps[indices]


def build_advantages(reward_dict, repeats, accelerator, weights=None):
    # Center per prompt; normalize globally.
    weights = weights or {}
    normalizer = sum(abs(float(weights.get(name, 1.0))) for name in reward_dict)
    if normalizer <= 0:
        raise ValueError('At least one reward advantage weight must be nonzero')
    result = torch.zeros_like(next(iter(reward_dict.values())))
    if len(result) % repeats:
        raise ValueError('Reward batch must contain complete repeated-prompt groups')
    standard_deviations = {name: accelerator.gather(scores).std(correction=0) + 1e-4
                           for name, scores in reward_dict.items()}
    for start in range(0, len(result), repeats):
        advantage = torch.zeros_like(result[start:start+repeats])
        for name, scores in reward_dict.items():
            group = scores[start:start+repeats]
            advantage = advantage + float(weights.get(name, 1.0)) * ((group-group.mean()) / standard_deviations[name])
        result[start:start+repeats] = advantage / normalizer
    return result



def sample_epoch_dual(pipe, prompts, neg_embeds, neg_pooled, reward_fns, config,
                      accelerator, sample_generator=None):
    bs = config.sampling_batch_size // 2 if config.train_guidance_scale > 1 else config.sampling_batch_size
    with accelerator.autocast():
        embeds, _, pooled, _ = pipe.encode_prompt(prompts, prompt_2=None, prompt_3=None,
                                                  do_classifier_free_guidance=False)
    embeds = embeds.repeat_interleave(config.num_samples_per_prompt, 0)
    pooled = pooled.repeat_interleave(config.num_samples_per_prompt, 0)
    repeated = [prompt for prompt in prompts for _ in range(config.num_samples_per_prompt)]
    trajectories, terminal, images = [], [], []
    for i in range(0, len(embeds), bs):
        with accelerator.autocast():
            x0, traj, times = sample_with_trajectory(
                pipe, embeds[i:i+bs], neg_embeds, pooled[i:i+bs], neg_pooled,
                config.num_train_inference_steps, config.train_guidance_scale,
                config.resolution, accelerator, sample_generator, config)
        decoded = pipe.vae.decode((x0 / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor).to(pipe.vae.dtype), return_dict=False)[0]
        images.append(pipe.image_processor.postprocess(decoded, output_type='pt'))
        trajectories.append(traj)
        terminal.append(x0)
    images = torch.cat(images)
    chunks = {name: [] for name, _ in reward_fns}
    for i in range(0, len(images), config.reward_batch_size):
        for name, reward in reward_fns:
            chunks[name].append(reward(images[i:i+config.reward_batch_size], repeated[i:i+config.reward_batch_size]))
    rewards = {name: torch.cat(values) for name, values in chunks.items()}
    advantages = build_advantages(rewards, config.num_samples_per_prompt, accelerator, config.reward_adv_weights)
    metrics = {f'rewards/{name}': float(scores.mean()) for name, scores in rewards.items()}
    metrics.update(advantages_mean=float(advantages.mean()), advantages_std=float(advantages.std()))
    return torch.cat(terminal).detach(), torch.cat(trajectories).detach(), times, embeds, pooled, advantages, metrics
