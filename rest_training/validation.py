import logging
import os
import json
import torch
import numpy as np
from PIL import Image
from .runtime import set_adapter
from .sampling import _set_teacher_rollout_timesteps, compute_student_columns
logger = logging.getLogger(__name__)

def _manual_denoise_eval(pipe, prompt_embeds, neg_embeds, neg_pooled, pooled_embeds,
                         sigmas, guidance_scale, resolution, generator, accelerator,
                         timesteps=None):
    # Use matched sigmas directly.
    device = pipe.device
    dtype = pipe.transformer.dtype
    batch_size = prompt_embeds.shape[0]
    num_channels = pipe.transformer.config.in_channels
    latent_h = resolution // 8
    shape = (batch_size, num_channels, latent_h, latent_h)

    sigmas_t = torch.tensor(sigmas, dtype=torch.float32, device=device)
    if timesteps is None:
        timesteps = sigmas_t * 1000.0
    else:
        timesteps = torch.tensor(timesteps, dtype=torch.float32, device=device)

    latents = torch.randn(shape, device=device, dtype=dtype, generator=generator)

    do_cfg = guidance_scale > 1.0
    block_starts = range(len(sigmas_t) - 1)
    for step_idx in block_starts:
        t = timesteps[step_idx]
        if do_cfg:
            model_input = torch.cat([latents, latents], dim=0)
            all_embeds = torch.cat([
                neg_embeds.expand(batch_size, -1, -1), prompt_embeds
            ], dim=0)
            all_pooled = torch.cat([
                neg_pooled.expand(batch_size, -1), pooled_embeds
            ], dim=0)
            t_expand = t.expand(batch_size * 2)
        else:
            model_input = latents
            all_embeds = prompt_embeds
            all_pooled = pooled_embeds
            t_expand = t.expand(batch_size)

        noise_pred = pipe.transformer(
            hidden_states=model_input.to(dtype),
            timestep=t_expand,
            encoder_hidden_states=all_embeds.to(dtype),
            pooled_projections=all_pooled.to(dtype),
            return_dict=False,
        )[0].float()

        if do_cfg:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        dt = sigmas_t[step_idx + 1] - sigmas_t[step_idx]
        latents = latents + noise_pred * dt

    lat = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    decoded = pipe.vae.decode(lat.to(pipe.vae.dtype), return_dict=False)[0]
    images = pipe.image_processor.postprocess(decoded, output_type="pt")
    return images.float()

def validate_dual(pipe, val_prompts, config, step, reward_fns, accelerator,
                   oss_manager=None, save_dir=None, teacher_holdout_prompts=None):
    import csv as csv_module
    from accelerate.utils import gather_object

    def _eval_pass(prompts, adapter_name, num_steps, guidance_scale, label, sigmas=None,
                   manual_denoise=False, timesteps=None,
                   save_images=True, seed_offset=0, image_dir_name=None):
        set_adapter(pipe.transformer, adapter_name)
        if manual_denoise:
            effective_steps = len(sigmas) - 1
            logger.info(f"[Step {step}] {label} validation (manual denoising, {effective_steps} NFE, CFG={guidance_scale})...")
        elif sigmas is not None:
            logger.info(f"[Step {step}] {label} validation (custom sigmas, {num_steps} steps, CFG={guidance_scale})...")
        else:
            logger.info(f"[Step {step}] {label} validation ({num_steps} steps, CFG={guidance_scale})...")

        neg_e = neg_p = None
        if manual_denoise and guidance_scale > 1.0:
            with torch.no_grad(), accelerator.autocast():
                neg_e, _, neg_p, _ = pipe.encode_prompt(
                    [""], prompt_2=None, prompt_3=None, do_classifier_free_guidance=False
                )

        bs = config.sampling_batch_size // 2 if guidance_scale > 1.0 else config.sampling_batch_size
        image_batches = []
        for i in range(0, len(prompts), bs):
            batch_prompts = prompts[i:i + bs]
            global_idx = seed_offset + i + accelerator.process_index * len(prompts)
            gen = torch.Generator(device=pipe.device).manual_seed(global_idx)
            with torch.no_grad(), accelerator.autocast():
                if manual_denoise:
                    prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
                        batch_prompts, prompt_2=None, prompt_3=None,
                        do_classifier_free_guidance=False
                    )
                    imgs = _manual_denoise_eval(
                        pipe, prompt_embeds, neg_e, neg_p, pooled_embeds,
                        sigmas, guidance_scale, config.resolution,
                        gen, accelerator, timesteps=timesteps,
                    )
                else:
                    imgs = pipe(
                        batch_prompts,
                        height=config.resolution, width=config.resolution,
                        num_inference_steps=num_steps, guidance_scale=guidance_scale,
                        generator=gen, output_type="pt", return_dict=False,
                        sigmas=sigmas,
                    )[0].float()
            image_batches.append(imgs)
        images = torch.cat(image_batches)

        def aggregate(name, fn):
            chunks = [
                fn(images[i:i + config.reward_batch_size],
                   prompts[i:i + config.reward_batch_size])
                for i in range(0, len(prompts), config.reward_batch_size)
            ]
            return torch.cat(chunks)

        scores = {name: aggregate(name, fn) for name, fn in reward_fns}

        # Reduce uneven shards.
        global_means = {}
        global_count = accelerator.reduce(
            torch.tensor(float(len(prompts)), device=images.device), reduction="sum"
        )
        for name, values in scores.items():
            global_sum = accelerator.reduce(values.detach().float().sum(), reduction="sum")
            global_mean = (global_sum / global_count).item()
            global_means[name] = global_mean
            accelerator.log({f"eval/{label}_{name}": global_mean}, step=step)
        total = sum(scores.values())
        total_sum = accelerator.reduce(total.detach().float().sum(), reduction="sum")
        accelerator.log({f"eval/{label}_rewards": (total_sum / global_count).item()}, step=step)

        # Upload per rank.
        image_urls = []
        if save_images and save_dir is not None:
            image_dir_name = image_dir_name or adapter_name
            eval_oss_prefix = str(getattr(config, "eval_oss_prefix", None) or "").strip()
            oss_eval_dir = os.path.join(
                eval_oss_prefix.rstrip("/") or str(save_dir),
                "eval", f"step{step}", image_dir_name,
            )

            for idx in range(len(images)):
                # Use unique global indices.
                global_idx = idx * num_processes + accelerator.process_index
                pil = Image.fromarray(
                    (images[idx].float().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                )
                pil = pil.resize((config.resolution, config.resolution))
                image_save_path = os.path.join(oss_eval_dir, f"{global_idx}.jpg")
                local_path = os.path.join(str(save_dir), "eval", f"step{step}",
                                          image_dir_name, f"{global_idx}.jpg")
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                pil.save(local_path)
                url = local_path
                if oss_manager is not None:
                    try:
                        url = oss_manager.upload_image(pil, image_save_path)
                    except Exception as exc:
                        logger.warning("OSS upload failed; local validation image retained: %s", exc)
                image_urls.append(url)

        return scores, image_urls, global_means

    num_processes = accelerator.num_processes

    with torch.no_grad():
        torch.cuda.empty_cache()
        teacher_scores, teacher_urls, teacher_means = _eval_pass(
            val_prompts, "evaluation", config.num_eval_inference_steps,
            config.eval_guidance_scale, "teacher"
        )
        torch.cuda.empty_cache()

    student_steps = getattr(config, "student_num_steps", 8)
    student_cfg = getattr(config, "student_eval_guidance_scale", 1.0)
    student_ts_cfg = getattr(config, "student_timesteps", None)
    _set_teacher_rollout_timesteps(pipe.scheduler, config.num_train_inference_steps, pipe.device, config)
    teacher_ts = pipe.scheduler.timesteps
    cols = compute_student_columns(
        pipe.scheduler, student_steps, teacher_ts,
        student_timesteps=student_ts_cfg,
    )
    matched_ts = [teacher_ts[col_i].item() for col_i, _ in cols]
    student_sigmas = [t / 1000.0 for t in matched_ts] + [0.0]
    logger.info(f"[Step {step}] Student eval (manual): {student_steps} NFE, "
                f"matched teacher timesteps {matched_ts} -> fine sigmas {student_sigmas}")
    with torch.no_grad():
        torch.cuda.empty_cache()
        student_scores, student_urls, student_means = _eval_pass(
            val_prompts, "student_old", student_steps, student_cfg, "student",
            sigmas=student_sigmas, manual_denoise=True,
        )
        torch.cuda.empty_cache()

        holdout_teacher_scores = {}
        holdout_teacher_urls = []
        holdout_teacher_means = {}
        if teacher_holdout_prompts:
            holdout_teacher_scores, holdout_teacher_urls, holdout_teacher_means = _eval_pass(
                teacher_holdout_prompts, "evaluation", config.num_eval_inference_steps,
                config.eval_guidance_scale, "teacher_train_holdout",
                seed_offset=1_000_000, image_dir_name="teacher_train_holdout",
            )
            torch.cuda.empty_cache()

    set_adapter(pipe.transformer, "default")

    def _pickscore_mean(means):
        for name, value in means.items():
            if name.lower() == "pickscore":
                return float(value)
        return None

    if accelerator.is_main_process:
        pickscore_metrics = {"epoch": int(step)}
        for key, means in (
            ("drawbench_teacher", teacher_means),
            ("drawbench_student", student_means),
            ("train_holdout_teacher", holdout_teacher_means),
        ):
            value = _pickscore_mean(means)
            if value is not None:
                pickscore_metrics[key] = value
        logger.info(f"Validation PickScore: {json.dumps(pickscore_metrics)}")

    teacher_keys = sorted(teacher_scores.keys())
    student_keys = sorted(student_scores.keys())

    all_prompts = gather_object(val_prompts)
    all_teacher_urls = gather_object(teacher_urls)
    all_student_urls = gather_object(student_urls)

    all_teacher_scores = {k: accelerator.gather(teacher_scores[k]).cpu() for k in teacher_keys}
    all_student_scores = {k: accelerator.gather(student_scores[k]).cpu() for k in student_keys}

    if accelerator.is_main_process and save_dir is not None:
        csv_path = os.path.join(str(save_dir), f"eval_step{step}.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        header = ["prompt", "teacher_image_url"]
        header += [f"teacher_{k}" for k in teacher_keys]
        header += ["student_image_url"]
        header += [f"student_{k}" for k in student_keys]

        n_total = len(all_prompts)
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv_module.writer(csvfile)
            writer.writerow(header)
            for idx in range(n_total):
                row = [all_prompts[idx]]
                row.append(all_teacher_urls[idx] if idx < len(all_teacher_urls) else "")
                row += [f"{all_teacher_scores[k][idx].item():.4f}" for k in teacher_keys]
                row.append(all_student_urls[idx] if idx < len(all_student_urls) else "")
                row += [f"{all_student_scores[k][idx].item():.4f}" for k in student_keys]
                writer.writerow(row)

        logger.info(f"Eval CSV saved to {csv_path} ({n_total} rows, ALL processes, teacher+student)")
        for k in teacher_keys:
            logger.info(f"  Teacher {k}: mean={all_teacher_scores[k].mean().item():.4f}")
        for k in student_keys:
            logger.info(f"  Student {k}: mean={all_student_scores[k].mean().item():.4f}")

    # Gather uneven shards as objects.
    if teacher_holdout_prompts:
        holdout_keys = sorted(holdout_teacher_scores.keys())
        holdout_rows = []
        for index, prompt in enumerate(teacher_holdout_prompts):
            row = {
                "prompt": prompt,
                "teacher_image_url": (
                    holdout_teacher_urls[index] if index < len(holdout_teacher_urls) else ""
                ),
            }
            row.update({
                f"teacher_{key}": float(holdout_teacher_scores[key][index].item())
                for key in holdout_keys
            })
            holdout_rows.append(row)
        all_holdout_rows = gather_object(holdout_rows)
        if all_holdout_rows and isinstance(all_holdout_rows[0], list):
            all_holdout_rows = [row for shard_rows in all_holdout_rows for row in shard_rows]
        if accelerator.is_main_process and save_dir is not None:
            holdout_csv_path = os.path.join(str(save_dir), f"teacher_holdout_eval_step{step}.csv")
            header = ["prompt", "teacher_image_url"] + [f"teacher_{key}" for key in holdout_keys]
            with open(holdout_csv_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv_module.DictWriter(csvfile, fieldnames=header)
                writer.writeheader()
                writer.writerows(all_holdout_rows)
            logger.info(
                f"Teacher holdout CSV saved to {holdout_csv_path} "
                f"({len(all_holdout_rows)} rows, ALL processes)"
            )

    return {
        "drawbench_teacher_pickscore": _pickscore_mean(teacher_means),
        "drawbench_student_pickscore": _pickscore_mean(student_means),
        "train_holdout_teacher_pickscore": _pickscore_mean(holdout_teacher_means),
    }
