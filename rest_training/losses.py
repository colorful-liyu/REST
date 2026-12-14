import contextlib
import torch
from .runtime import adapter_host, model_forward

def compute_loss(model, latent, prompt_embeds, pooled_embeds, advantages, timestep, config, accelerator,
                 generator=None):
    host = adapter_host(model)
    host.set_adapter("default")

    sigma = (timestep / 1000).view(-1, 1, 1, 1)
    noise = torch.randn(latent.shape, device=latent.device, dtype=latent.dtype,
                        generator=generator)
    sample = (1 - sigma) * latent + sigma * noise

    with torch.no_grad():
        with host.disable_adapter():
            base_v = model_forward(model, sample, timestep, prompt_embeds, pooled_embeds, accelerator)
        host.set_adapter("old")
        old_v = model_forward(model, sample, timestep, prompt_embeds, pooled_embeds, accelerator)
    host.set_adapter("default")

    velocity = model_forward(model, sample, timestep, prompt_embeds, pooled_embeds, accelerator)

    reward_direction = noise - latent
    scaled_adv = config.reward_multiplier * advantages.view(-1, 1, 1, 1)
    target_velocity = scaled_adv * (reward_direction - old_v) + base_v
    per_sample = ((velocity - target_velocity.detach()) ** 2).mean(dim=tuple(range(1, velocity.ndim)))

    K = config.num_loss_targets_per_sample
    if K > 1:
        assert per_sample.shape[0] % K == 0, "loss batch size must be divisible by num_loss_targets_per_sample"
        per_sample = per_sample.view(-1, K).mean(dim=1)
    loss = per_sample.mean()

    metrics = {
        "loss": loss.item(),
        "target_velocity_norm": (target_velocity**2).mean().item(),
        "output_delta_norm": ((velocity - base_v) ** 2).mean().item(),
    }
    return loss, metrics

def _dmd_use_shifted_sigma_table(config):
    return bool(getattr(config, "dmd_use_shifted_sigma_table", False))

def _dmd_scheduler_shift(config):
    shift = getattr(config, "dmd_scheduler_shift", None)
    if shift is None:
        shift = 3.0
    shift = float(shift)
    if shift <= 0:
        raise ValueError(f"dmd_scheduler_shift must be positive, got {shift}")
    return shift

def _dmd_shift_raw_sigmas(raw_sigmas, shift):
    raw = raw_sigmas.float()
    return shift * raw / (1.0 + (shift - 1.0) * raw)

def _dmd_raw_timestep_to_sigma_and_model_timestep(timesteps, config):
    raw_timesteps = timesteps.float()
    raw_sigmas = raw_timesteps / 1000.0
    if _dmd_use_shifted_sigma_table(config):
        sigmas = _dmd_shift_raw_sigmas(raw_sigmas, _dmd_scheduler_shift(config))
        model_timesteps = sigmas * 1000.0
    else:
        sigmas = raw_sigmas
        model_timesteps = raw_timesteps
    return model_timesteps, sigmas

def _dmd_sample_timesteps(batch_size, min_step, max_step, device, config=None, sampling="uniform",
                          generator=None, logit_mean=None, logit_std=None):
    min_step = float(min_step)
    max_step = float(max_step)
    sampling = str(sampling or "uniform").lower()
    if sampling not in ("uniform", "logit_normal"):
        raise ValueError(f"Unsupported DMD timestep sampling mode: {sampling}")

    use_shifted = config is not None and _dmd_use_shifted_sigma_table(config)
    if sampling == "logit_normal":
        mean = float(
            getattr(config, "dmd_fake_logit_mean", 0.0) if logit_mean is None and config is not None
            else 0.0 if logit_mean is None else logit_mean
        )
        std = float(
            getattr(config, "dmd_fake_logit_std", 1.0) if logit_std is None and config is not None
            else 1.0 if logit_std is None else logit_std
        )
        if std <= 0:
            raise ValueError(f"DMD logit-normal std must be positive, got {std}")
        z = torch.randn(batch_size, device=device, generator=generator) * std + mean
        u = torch.sigmoid(z)
        step_range = max_step - min_step + 1.0
        raw_timesteps = (u * step_range).floor().clamp(0, step_range - 1.0) + min_step
    elif use_shifted:
        raw_timesteps = torch.randint(
            int(round(min_step)), int(round(max_step)) + 1,
            (batch_size,), device=device, generator=generator,
        ).float()
    else:
        raw_timesteps = torch.empty(batch_size, device=device, dtype=torch.float32).uniform_(min_step, max_step)

    if config is None:
        model_timesteps = raw_timesteps
        sigmas = raw_timesteps / 1000.0
    else:
        model_timesteps, sigmas = _dmd_raw_timestep_to_sigma_and_model_timestep(raw_timesteps, config)
    return model_timesteps, sigmas.view(batch_size, 1, 1, 1), raw_timesteps

def _dmd_predict_velocity(model, adapter_name, latents, timesteps, embeds, pooled,
                          negative_embeds, negative_pooled, guidance_scale, accelerator):
    host = adapter_host(model)
    host.set_adapter(adapter_name)
    batch_size = latents.shape[0]
    if guidance_scale > 1.0:
        if negative_embeds is None or negative_pooled is None:
            raise ValueError("DMD CFG prediction requires negative prompt embeddings")
        model_input = torch.cat([latents, latents], dim=0)
        all_embeds = torch.cat([negative_embeds.expand(batch_size, -1, -1), embeds], dim=0)
        all_pooled = torch.cat([negative_pooled.expand(batch_size, -1), pooled], dim=0)
        all_timesteps = torch.cat([timesteps, timesteps], dim=0)
        velocity = model_forward(model, model_input, all_timesteps, all_embeds, all_pooled, accelerator)
        velocity_uncond, velocity_cond = velocity[:batch_size], velocity[batch_size:]
        return velocity_uncond + guidance_scale * (velocity_cond - velocity_uncond)
    return model_forward(model, latents, timesteps, embeds, pooled, accelerator)

def dmd_teacher_trajectory_x0(model, traj_latents, traj_timesteps, aligned_columns,
                              embeds, pooled, negative_embeds, negative_pooled,
                              config, accelerator, generator=None, requires_grad=True):
    batch_size = traj_latents.shape[0]
    device = traj_latents.device
    dtype = next(model.parameters()).dtype
    aligned_columns_t = torch.tensor(aligned_columns, device=device, dtype=torch.long)
    selected_positions = torch.randint(
        0, len(aligned_columns), (batch_size,), device=device, generator=generator,
    )
    selected_columns = aligned_columns_t[selected_positions]
    batch_indices = torch.arange(batch_size, device=device)
    xt = traj_latents[batch_indices, selected_columns].detach().to(dtype)
    timesteps = traj_timesteps[selected_columns].float()
    sigmas = (timesteps / 1000.0).view(batch_size, 1, 1, 1)
    guidance_scale = float(getattr(config, "dmd_generator_guidance_scale", 1.0))
    context = contextlib.nullcontext() if requires_grad else torch.no_grad()
    with context, accelerator.autocast():
        velocity = _dmd_predict_velocity(
            model, "student", xt, timesteps, embeds, pooled,
            negative_embeds, negative_pooled, guidance_scale, accelerator,
        )
        x0_pred = xt.float() - sigmas * velocity.float()
    adapter_host(model).set_adapter("student")
    return x0_pred.to(dtype), {
        "steps": 1.0,
        "source_timestep_mean": timesteps.mean().item(),
        "source_timestep_min": timesteps.min().item(),
        "source_timestep_max": timesteps.max().item(),
    }

def compute_dmd_fake_loss(model, embeds, pooled, negative_embeds, negative_pooled,
                          config, accelerator, generator=None, traj_latents=None,
                          traj_timesteps=None, aligned_columns=None,
                          x0_fake=None, source_info=None):
    if x0_fake is None:
        with torch.no_grad():
            x0_fake, source_info = _dmd_generate_x0(
                model, embeds, pooled, negative_embeds, negative_pooled,
                config, accelerator, generator=generator, requires_grad=False,
                traj_latents=traj_latents, traj_timesteps=traj_timesteps,
                aligned_columns=aligned_columns,
            )
            x0_fake = x0_fake.detach()
    elif source_info is None:
        raise ValueError("Cached Fake x0 requires its source_info")
    else:
        x0_fake = x0_fake.detach()
    batch_size = x0_fake.shape[0]
    min_step = float(getattr(config, "dmd_fake_min_step", 0.0))
    max_step = float(getattr(config, "dmd_fake_max_step", 999.0))
    sampling = str(getattr(config, "dmd_fake_timestep_sampling", "uniform")).lower()
    timesteps, sigmas, raw_timesteps = _dmd_sample_timesteps(
        batch_size, min_step, max_step, x0_fake.device,
        config=config, sampling=sampling, generator=generator,
    )
    noise = torch.randn_like(x0_fake)
    noisy_latents = (1.0 - sigmas) * x0_fake.float() + sigmas * noise.float()
    guidance_scale = float(getattr(config, "dmd_fake_guidance_scale", 1.0))
    with accelerator.autocast():
        pred_velocity = _dmd_predict_velocity(
            model, "fake", noisy_latents.to(x0_fake.dtype), timesteps, embeds, pooled,
            negative_embeds, negative_pooled, guidance_scale, accelerator,
        )
    target = noise.float() - x0_fake.float()
    loss_raw = (pred_velocity.float() - target) ** 2
    if config.dmd_fake_loss_weighting != "sd3" or sampling != "logit_normal":
        raise ValueError("Paper Fake training requires SD3 logit-normal sampling/weighting")
    weight = torch.ones(batch_size, device=x0_fake.device, dtype=torch.float32)
    loss = (weight * loss_raw.reshape(batch_size, -1).mean(dim=1)).mean()
    adapter_host(model).set_adapter("fake")
    return loss, {
        "student_dmd_fake_loss": loss.item(),
        "student_dmd_fake_gen_steps": source_info["steps"],
        "student_dmd_fake_target_norm": target.pow(2).mean().item(),
        "student_dmd_fake_raw_timestep_mean": raw_timesteps.float().mean().item(),
        "student_dmd_fake_raw_timestep_min": raw_timesteps.float().min().item(),
        "student_dmd_fake_raw_timestep_max": raw_timesteps.float().max().item(),
        "student_dmd_fake_model_timestep_mean": timesteps.float().mean().item(),
        "student_dmd_fake_sigma_mean": sigmas.float().mean().item(),
        "student_dmd_fake_sigma_min": sigmas.float().min().item(),
        "student_dmd_fake_sigma_max": sigmas.float().max().item(),
        "student_dmd_fake_loss_weight_mean": weight.float().mean().item(),
        "student_dmd_fake_loss_weight_max": weight.float().max().item(),
        "student_dmd_source_timestep_mean": source_info["source_timestep_mean"],
        "student_dmd_source_timestep_min": source_info["source_timestep_min"],
        "student_dmd_source_timestep_max": source_info["source_timestep_max"],
    }

def compute_dmd_generator_loss(model, embeds, pooled, negative_embeds, negative_pooled,
                               config, accelerator, generator=None, traj_latents=None,
                               traj_timesteps=None, aligned_columns=None, advantages=None):
    x0_gen, source_info = _dmd_generate_x0(
        model, embeds, pooled, negative_embeds, negative_pooled,
        config, accelerator, generator=generator, requires_grad=True,
        traj_latents=traj_latents, traj_timesteps=traj_timesteps,
        aligned_columns=aligned_columns,
    )
    batch_size = x0_gen.shape[0]
    min_step = float(getattr(config, "dmd_min_step", 20.0))
    max_step = float(getattr(config, "dmd_max_step", 980.0))
    sampling = str(getattr(config, "dmd_generator_timestep_sampling", "uniform")).lower()
    logit_mean = float(getattr(
        config, "dmd_generator_logit_mean", getattr(config, "dmd_fake_logit_mean", 0.0)
    ))
    logit_std = float(getattr(
        config, "dmd_generator_logit_std", getattr(config, "dmd_fake_logit_std", 1.0)
    ))
    timesteps, sigmas, raw_timesteps = _dmd_sample_timesteps(
        batch_size, min_step, max_step, x0_gen.device,
        config=config, sampling=sampling, generator=generator,
        logit_mean=logit_mean, logit_std=logit_std,
    )
    noise = torch.randn_like(x0_gen)
    noisy_latents = (1.0 - sigmas) * x0_gen.float() + sigmas * noise.float()

    real_adapter = getattr(config, "dmd_real_adapter", "old")
    real_guidance = float(getattr(config, "dmd_real_guidance_scale", getattr(config, "train_guidance_scale", 1.0)))
    fake_guidance = float(getattr(config, "dmd_fake_guidance_scale", 1.0))
    with torch.no_grad(), accelerator.autocast():
        pred_real_v = _dmd_predict_velocity(
            model, real_adapter, noisy_latents.to(x0_gen.dtype), timesteps, embeds, pooled,
            negative_embeds, negative_pooled, real_guidance, accelerator,
        )
        pred_fake_v = _dmd_predict_velocity(
            model, "fake", noisy_latents.to(x0_gen.dtype), timesteps, embeds, pooled,
            negative_embeds, negative_pooled, fake_guidance, accelerator,
        )
        pred_real_x0 = noisy_latents.float() - sigmas * pred_real_v.float()
        pred_fake_x0 = noisy_latents.float() - sigmas * pred_fake_v.float()
        p_real = x0_gen.detach().float() - pred_real_x0
        p_fake = x0_gen.detach().float() - pred_fake_x0
        grad = p_real - p_fake
        if bool(getattr(config, "dmd_gradient_normalization", True)):
            grad = grad / (p_real.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
        grad = torch.nan_to_num(grad)
    dmd_target = (x0_gen.float() - grad).detach()
    per_sample_loss = 0.5 * (x0_gen.float() - dmd_target).pow(2).flatten(1).mean(dim=1)
    use_awm_weight = False
    awm_weight = torch.ones_like(per_sample_loss)
    loss = (per_sample_loss * awm_weight).mean()
    adapter_host(model).set_adapter("student")
    return loss, {
        "student_loss": loss.item(),
        "student_dmd_loss": loss.item(),
        "student_dmd_unweighted_loss": per_sample_loss.mean().item(),
        "student_dmd_awm_weight_mean": awm_weight.mean().item(),
        "student_dmd_awm_weight_min": awm_weight.min().item(),
        "student_dmd_awm_weight_max": awm_weight.max().item(),
        "student_dmd_awm_weighting_enabled": float(use_awm_weight),
        "student_dmd_gradient_norm": torch.norm(grad).item(),
        "student_dmd_gen_steps": source_info["steps"],
        "student_dmd_real_x0_norm": pred_real_x0.pow(2).mean().item(),
        "student_dmd_fake_x0_norm": pred_fake_x0.pow(2).mean().item(),
        "student_dmd_raw_timestep_mean": raw_timesteps.float().mean().item(),
        "student_dmd_raw_timestep_min": raw_timesteps.float().min().item(),
        "student_dmd_raw_timestep_max": raw_timesteps.float().max().item(),
        "student_dmd_model_timestep_mean": timesteps.float().mean().item(),
        "student_dmd_sigma_mean": sigmas.float().mean().item(),
        "student_dmd_sigma_min": sigmas.float().min().item(),
        "student_dmd_sigma_max": sigmas.float().max().item(),
        "student_dmd_generator_logit_normal": float(sampling == "logit_normal"),
    }

def _dmd_generate_x0(model, embeds, pooled, negative_embeds, negative_pooled,
                     config, accelerator, generator=None, requires_grad=True,
                     traj_latents=None, traj_timesteps=None, aligned_columns=None):
    if traj_latents is None or traj_timesteps is None or not aligned_columns:
        raise ValueError("DMD requires the shared detached Teacher trajectory and source columns")
    return dmd_teacher_trajectory_x0(
        model, traj_latents, traj_timesteps, aligned_columns, embeds, pooled,
        negative_embeds, negative_pooled, config, accelerator, generator, requires_grad)


def awm_loss(student_v, old_v, target_v, advantages, config):
    clip = float(config.adv_clip_max)
    weights = config.student_reward_multiplier * (advantages.clamp(-clip, clip) / clip + config.adv_shift)
    per_sample = (student_v - target_v.detach()).square().flatten(1).mean(1)
    kl_old = (student_v - old_v.detach()).square().flatten(1).mean(1).mean()
    loss = (weights.reshape(-1) * per_sample).mean() + config.student_kl_beta_old * kl_old
    return loss, {"student_loss": loss.item(), "kl_old": kl_old.item(),
                  "residual_gt_student": per_sample.mean().item()}


def compute_student_loss_single(model, traj_latents, traj_timesteps, col_i, col_next,
                                embeds, pooled, advantages, config, accelerator):
    xt, x_next = traj_latents[:, col_i], traj_latents[:, col_next]
    sigma = traj_timesteps[col_i] / 1000.0
    sigma_next = traj_timesteps[col_next] / 1000.0 if col_next < len(traj_timesteps) else sigma.new_zeros(())
    target = ((x_next - xt) / (sigma_next - sigma)).to(xt.dtype)
    timestep = traj_timesteps[col_i].expand(len(xt))
    with torch.no_grad():
        adapter_host(model).set_adapter("student_old")
        old_v = model_forward(model, xt, timestep, embeds, pooled, accelerator)
    adapter_host(model).set_adapter("student")
    student_v = model_forward(model, xt, timestep, embeds, pooled, accelerator)
    return awm_loss(student_v, old_v, target, advantages, config)
