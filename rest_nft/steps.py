import torch
from .core import nft_teacher_loss, awm_student_loss
from .dmd import align_source_timestep, select_source_columns, sample_dmd_timesteps, dmd_distribution_matching_loss
from .runtime import LOGGER, activate_adapter, adapter_host, manual_grad_allreduce, _forward, _reduce_metric_totals

def train_teacher_step(pipe, optimizer, params, sample, schedule, config, accelerator):
    model = pipe.transformer
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sample_count = sample["x0"].shape[0]
    sample_order = torch.randperm(sample_count, device=accelerator.device)
    timestep_orders = torch.stack(
        [
            torch.randperm(config.teacher_num_steps, device=accelerator.device)
            for _ in range(sample_count)
        ], dim=0,
    )
    accumulation_count = (
        sample_count // config.teacher_micro_batch_size * config.teacher_train_timesteps
    )
    totals = {}
    calls = 0

    for start in range(0, sample_count, config.teacher_micro_batch_size):
        indices = sample_order[start : start + config.teacher_micro_batch_size]
        x0 = sample["x0"][indices]
        embeds = sample["embeds"][indices]
        pooled = sample["pooled"][indices]
        advantages = sample["advantages"][indices]
        time_indices = timestep_orders[indices]

        for slot in range(config.teacher_train_timesteps):
            selected = time_indices[:, slot]
            timesteps = schedule["teacher_timesteps"][selected]
            sigma = timesteps / 1000.0
            expanded = sigma.reshape(-1, *([1] * (x0.ndim - 1)))
            noise = torch.randn_like(x0.float())
            xt = ((1.0 - expanded) * x0 + expanded * noise).to(
                pipe._nft_rest_inference_dtype
            )

            activate_adapter(model, "old")
            with torch.no_grad():
                old_prediction = _forward(model, xt, timesteps, embeds, pooled).detach()
            activate_adapter(model, "default", params)
            forward_prediction = _forward(model, xt, timesteps, embeds, pooled)
            with torch.no_grad(), adapter_host(model).disable_adapter():
                reference_prediction = _forward(model, xt, timesteps, embeds, pooled).detach()
            activate_adapter(model, "default", params)

            loss, metrics = nft_teacher_loss(
                x0=x0,
                xt=xt,
                sigma=sigma,
                forward_prediction=forward_prediction,
                old_prediction=old_prediction,
                reference_prediction=reference_prediction,
                advantages=advantages,
                interpolation_beta=config.nft_interpolation_beta,
                advantage_clip=config.teacher_adv_clip,
                kl_to_base=config.teacher_kl_to_base,
            )
            (loss / accumulation_count).backward()
            calls += 1
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + float(value)

    if calls != accumulation_count:
        raise RuntimeError(f"Teacher accumulation mismatch: {calls} != {accumulation_count}")
    manual_grad_allreduce(params, accelerator.num_processes)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
    activate_adapter(model, "default", params)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metrics = _reduce_metric_totals(totals, calls, accelerator)
    metrics["teacher_grad_norm"] = float(grad_norm)
    return metrics

def train_student_step(pipe, optimizer, params, sample, schedule, config, accelerator):
    model = pipe.transformer
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sample_count = sample["trajectory"].shape[0]
    order = torch.randperm(sample_count, device=accelerator.device)
    interval_count = len(schedule["columns"])
    accumulation_count = sample_count // config.loss_batch_size * interval_count
    totals = {}
    calls = 0

    for start in range(0, sample_count, config.loss_batch_size):
        indices = order[start : start + config.loss_batch_size]
        trajectory = sample["trajectory"][indices]
        embeds = sample["embeds"][indices]
        pooled = sample["pooled"][indices]
        advantages = sample["advantages"][indices]

        for interval in range(interval_count):
            start_column = int(schedule["columns"][interval])
            end_column = int(schedule["end_columns"][interval])
            start_latent = trajectory[:, start_column]
            end_latent = trajectory[:, end_column]
            timestep = schedule["student_model_timesteps"][interval].expand(
                start_latent.shape[0]
            )

            activate_adapter(model, "student_old")
            with torch.no_grad():
                student_old_prediction = _forward(
                    model, start_latent, timestep, embeds, pooled
                ).detach()
            activate_adapter(model, "student", params)
            student_prediction = _forward(model, start_latent, timestep, embeds, pooled)
            loss, metrics = awm_student_loss(
                student_prediction=student_prediction,
                student_old_prediction=student_old_prediction,
                start_latent=start_latent,
                end_latent=end_latent,
                sigma_start=schedule["start_sigmas"][interval],
                sigma_end=schedule["end_sigmas"][interval],
                advantages=advantages,
                reward_multiplier=config.student_reward_multiplier,
                advantage_clip=config.student_adv_clip,
                advantage_shift=config.student_adv_shift,
                kl_to_old=config.student_kl_to_old,
                kl_to_teacher=config.student_kl_to_teacher,
            )
            activate_adapter(model, "student", params)
            (loss / accumulation_count).backward()
            calls += 1
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + float(value)

    if calls != accumulation_count:
        raise RuntimeError(f"Student accumulation mismatch: {calls} != {accumulation_count}")
    manual_grad_allreduce(params, accelerator.num_processes)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
    activate_adapter(model, "student", params)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metrics = _reduce_metric_totals(totals, calls, accelerator)
    metrics["student_grad_norm"] = float(grad_norm)
    return metrics

def _dmd_timestep_batch(config, batch_size, device, *, fake, generator=None):
    prefix = "dmd_fake" if fake else "dmd"
    sampling = str(
        getattr(
            config,
            "dmd_fake_timestep_sampling" if fake else "dmd_generator_timestep_sampling",
            "logit_normal",
        )
    )
    return sample_dmd_timesteps(
        batch_size,
        float(getattr(config, f"{prefix}_min_step", 0.0 if fake else 20.0)),
        float(getattr(config, f"{prefix}_max_step", 999.0 if fake else 980.0)),
        device,
        sampling=sampling,
        logit_mean=float(getattr(config, f"{prefix}_logit_mean", 0.0)),
        logit_std=float(getattr(config, f"{prefix}_logit_std", 1.0)),
        use_shifted_sigma_table=bool(getattr(config, "dmd_use_shifted_sigma_table", True)),
        scheduler_shift=float(getattr(config, "dmd_scheduler_shift", 3.0)),
        generator=generator,
    )

def _dmd_source_x0(
    model, trajectory, embeds, pooled, source_column, source_timestep, source_sigma,
    *, requires_grad,
):
    if isinstance(source_column, torch.Tensor) and source_column.ndim == 1:
        rows = torch.arange(trajectory.shape[0], device=trajectory.device)
        latent = trajectory[rows, source_column].detach()
        source_sigma = source_sigma.reshape(-1, *([1] * (latent.ndim - 1)))
    else:
        latent = trajectory[:, source_column].detach()
    timestep = source_timestep.expand(latent.shape[0])
    context = torch.enable_grad() if requires_grad else torch.no_grad()
    with context:
        velocity = _forward(model, latent, timestep, embeds, pooled)
        x0 = latent.float() - source_sigma.float() * velocity.float()
    return x0.to(latent.dtype)

def _dmd_fake_loss(
    pipe, trajectory, embeds, pooled, schedule, source_column, config, generator=None,
):
    model = pipe.transformer
    source_column = select_source_columns(
        schedule, len(trajectory), trajectory.device,
        random_per_sample=bool(getattr(config, "dmd_random_stop_idx", False)),
        fixed_column=source_column, generator=generator,
    )
    activate_adapter(model, "student")
    x0_fake = _dmd_source_x0(
        model, trajectory, embeds, pooled, source_column,
        schedule["teacher_model_timesteps"][source_column],
        schedule["teacher_sigmas"][source_column], requires_grad=False,
    ).detach()
    timesteps, sigmas, raw_timesteps = _dmd_timestep_batch(
        config, len(x0_fake), x0_fake.device, fake=True, generator=generator
    )
    noise = torch.randn(
        x0_fake.shape, device=x0_fake.device, dtype=x0_fake.dtype, generator=generator
    )
    noisy = ((1.0 - sigmas) * x0_fake.float() + sigmas * noise.float()).to(x0_fake.dtype)
    activate_adapter(model, "fake")
    prediction = _forward(model, noisy, timesteps, embeds, pooled)
    target = noise.float() - x0_fake.float()
    raw_loss = (prediction.float() - target).square().flatten(1).mean(dim=1)
    weighting = str(getattr(config, "dmd_fake_loss_weighting", "sd3")).lower()
    if weighting == "sd3":
        from diffusers.training_utils import compute_loss_weighting_for_sd3

        weights = compute_loss_weighting_for_sd3(
            weighting_scheme=str(getattr(config, "dmd_fake_timestep_sampling", "logit_normal")),
            sigmas=sigmas,
        ).reshape(-1).float()
    elif weighting == "none":
        weights = torch.ones_like(raw_loss)
    else:
        raise ValueError(f"Unsupported dmd_fake_loss_weighting={weighting!r}")
    loss = (weights * raw_loss).mean()
    return loss, {
        "student_dmd_fake_loss": loss.detach(),
        "student_dmd_fake_raw_timestep_mean": raw_timesteps.mean().detach(),
        "student_dmd_fake_sigma_mean": sigmas.mean().detach(),
        "student_dmd_fake_loss_weight_mean": weights.mean().detach(),
    }

def _dmd_generator_loss(
    pipe, trajectory, embeds, pooled, schedule, source_column, config, generator=None,
):
    model = pipe.transformer
    source_column = select_source_columns(
        schedule, len(trajectory), trajectory.device,
        random_per_sample=bool(getattr(config, "dmd_random_stop_idx", False)),
        fixed_column=source_column, generator=generator,
    )
    activate_adapter(model, "student")
    x0_gen = _dmd_source_x0(
        model, trajectory, embeds, pooled, source_column,
        schedule["teacher_model_timesteps"][source_column],
        schedule["teacher_sigmas"][source_column], requires_grad=True,
    )
    timesteps, sigmas, raw_timesteps = _dmd_timestep_batch(
        config, len(x0_gen), x0_gen.device, fake=False, generator=generator
    )
    noise = torch.randn(
        x0_gen.shape, device=x0_gen.device, dtype=x0_gen.dtype, generator=generator
    )
    noisy = ((1.0 - sigmas) * x0_gen.float() + sigmas * noise.float()).to(x0_gen.dtype)
    with torch.no_grad():
        activate_adapter(model, str(getattr(config, "dmd_real_adapter", "old")))
        real_velocity = _forward(model, noisy, timesteps, embeds, pooled)
        activate_adapter(model, "fake")
        fake_velocity = _forward(model, noisy, timesteps, embeds, pooled)
        real_x0 = noisy.float() - sigmas * real_velocity.float()
        fake_x0 = noisy.float() - sigmas * fake_velocity.float()
    loss, metrics = dmd_distribution_matching_loss(
        x0_gen, real_x0, fake_x0,
        gradient_normalization=bool(getattr(config, "dmd_gradient_normalization", True)),
    )
    metrics.update({
        "student_dmd_raw_timestep_mean": raw_timesteps.mean().detach(),
        "student_dmd_sigma_mean": sigmas.mean().detach(),
    })
    activate_adapter(model, "student")
    return loss, metrics

def train_student_awm_dmd_step(
    pipe, student_optimizer, fake_optimizer, student_params, fake_params,
    sample, schedule, config, accelerator,
):
    model = pipe.transformer
    model.train()
    sample_count = sample["trajectory"].shape[0]
    batch_size = int(config.loss_batch_size)
    num_batches = sample_count // batch_size
    source_column, source_timestep = align_source_timestep(
        schedule["teacher_model_timesteps"], float(config.dmd_teacher_source_timestep)
    )
    LOGGER.info(
        "DMD trajectory source target=%s resolved_column=%d timestep=%.6f sigma=%.9f",
        config.dmd_teacher_source_timestep, source_column, float(source_timestep),
        float(schedule["teacher_sigmas"][source_column]),
    )
    generator = torch.Generator(device=accelerator.device).manual_seed(
        int(config.seed) + accelerator.process_index + 30_000_000
        + int(sample.get("step", 0)) * 1000
    )

    LOGGER.info("DMD source_mode=%s columns=%s kl_to_student_ema=%s",
                "random_per_sample" if getattr(config, "dmd_random_stop_idx", False) else "fixed",
                schedule["dmd_target_columns"].tolist(), config.student_kl_to_old)
    fake_totals = {}
    fake_grad_norm_sum = 0.0
    fake_order = torch.randperm(sample_count, device=accelerator.device, generator=generator)
    for indices in fake_order.split(batch_size):
        fake_optimizer.zero_grad(set_to_none=True)
        loss, metrics = _dmd_fake_loss(
            pipe, sample["trajectory"][indices], sample["embeds"][indices],
            sample["pooled"][indices], schedule, source_column, config, generator,
        )
        activate_adapter(model, "fake", fake_params)
        loss.backward()
        manual_grad_allreduce(fake_params, accelerator.num_processes)
        fake_grad_norm_sum += float(torch.nn.utils.clip_grad_norm_(fake_params, config.max_grad_norm))
        fake_optimizer.step()
        for name, value in metrics.items():
            fake_totals[name] = fake_totals.get(name, 0.0) + float(value)

    student_optimizer.zero_grad(set_to_none=True)
    awm_totals = {}
    dmd_totals = {}
    interval_count = len(schedule["columns"])
    awm_calls = num_batches * interval_count
    student_order = torch.randperm(sample_count, device=accelerator.device, generator=generator)
    for indices in student_order.split(batch_size):
        trajectory = sample["trajectory"][indices]
        embeds = sample["embeds"][indices]
        pooled = sample["pooled"][indices]
        advantages = sample["advantages"][indices]
        for interval in range(interval_count):
            start_column = int(schedule["columns"][interval])
            end_column = int(schedule["end_columns"][interval])
            start_latent = trajectory[:, start_column]
            end_latent = trajectory[:, end_column]
            timestep = schedule["student_model_timesteps"][interval].expand(len(indices))
            activate_adapter(model, "student_old")
            with torch.no_grad():
                old_prediction = _forward(model, start_latent, timestep, embeds, pooled)
            activate_adapter(model, "student", student_params)
            prediction = _forward(model, start_latent, timestep, embeds, pooled)
            loss, metrics = awm_student_loss(
                prediction, old_prediction, start_latent, end_latent,
                schedule["start_sigmas"][interval], schedule["end_sigmas"][interval],
                advantages, config.student_reward_multiplier, config.student_adv_clip,
                config.student_adv_shift, config.student_kl_to_old,
                config.student_kl_to_teacher,
            )
            (loss * float(config.amd_loss_weight) / awm_calls).backward()
            for name, value in metrics.items():
                awm_totals[f"student_amd_{name}"] = (
                    awm_totals.get(f"student_amd_{name}", 0.0) + float(value)
                )

    dmd_order = torch.randperm(sample_count, device=accelerator.device, generator=generator)
    for indices in dmd_order.split(batch_size):
        loss, metrics = _dmd_generator_loss(
            pipe, sample["trajectory"][indices], sample["embeds"][indices],
            sample["pooled"][indices], schedule, source_column, config, generator,
        )
        activate_adapter(model, "student", student_params)
        (loss * float(config.dmd_loss_weight) / num_batches).backward()
        for name, value in metrics.items():
            dmd_totals[name] = dmd_totals.get(name, 0.0) + float(value)

    manual_grad_allreduce(student_params, accelerator.num_processes)
    student_grad_norm = torch.nn.utils.clip_grad_norm_(student_params, config.max_grad_norm)
    activate_adapter(model, "student", student_params)
    student_optimizer.step()
    student_optimizer.zero_grad(set_to_none=True)
    fake_optimizer.zero_grad(set_to_none=True)

    result = _reduce_metric_totals(awm_totals, awm_calls, accelerator)
    result.update(_reduce_metric_totals(dmd_totals, num_batches, accelerator))
    result.update(_reduce_metric_totals(fake_totals, num_batches, accelerator))
    result["student_loss"] = (
        float(config.amd_loss_weight) * result["student_amd_student_loss"]
        + float(config.dmd_loss_weight) * result["student_dmd_generator_loss"]
    )
    fake_grad_norm_mean = accelerator.reduce(
        torch.tensor(fake_grad_norm_sum / num_batches, device=accelerator.device),
        reduction="mean",
    )
    result.update({
        "student_grad_norm": float(student_grad_norm),
        "student_dmd_fake_grad_norm_mean": float(fake_grad_norm_mean),
        "student_dmd_fake_updates": float(num_batches),
        "student_dmd_random_source": float(bool(getattr(config, "dmd_random_stop_idx", False))),
        "student_dmd_source_count": float(len(schedule["dmd_target_columns"]) if getattr(config, "dmd_random_stop_idx", False) else 1),
        "student_dmd_generator_backward_count": float(num_batches),
        "student_amd_accum_steps": float(awm_calls),
        "student_optimizer_steps": 1.0,
        "student_dmd_source_column": float(source_column),
        "student_dmd_source_timestep": float(source_timestep),
        "student_dmd_source_sigma": float(schedule["teacher_sigmas"][source_column]),
    })
    return result
