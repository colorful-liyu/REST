import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from accelerate.utils import gather_object
from .config import student_enabled
from .runtime import LOGGER, activate_adapter, encode_prompts, score_images, _assert_rollout_schedule
from .sampling import prepare_initial_latents, sample_sd3, sample_student_euler
from rest_training.storage import validate_oss_prefix

def _to_pil(image):
    array = (
        image.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255
    ).round().astype(np.uint8)
    return Image.fromarray(array)

def _save_eval_image(image, label, step, global_index, config, oss_manager):
    filename = f"{global_index}.jpg"
    if oss_manager is not None:
        prefix = str(config.eval_oss_prefix).rstrip("/")
        validate_oss_prefix(prefix)
        destination = f"{prefix}/eval/step{step}/{label}/{filename}"
        return oss_manager.upload_image(_to_pil(image), destination)
    destination = Path(config.save_dir) / "eval" / f"step{step}" / label / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    _to_pil(image).save(destination)
    return str(destination.resolve())

def _flatten_gathered_rows(value):
    if not isinstance(value, list):
        return [value]
    if not value:
        return []
    if isinstance(value[0], dict):
        return value
    flattened = []
    for item in value:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened

@torch.no_grad()
def validate_three_way(
    pipe, local_prompts, reward_model, schedule, config, step, accelerator, oss_manager
):
    LOGGER.info("[Step %d] starting same-prompt/same-noise three-way validation", step)
    pipe.transformer.eval()
    local_rows = []
    student_label = f"student_euler{int(config.student_num_steps)}"
    local_sums = {"teacher_dpm2": 0.0, "teacher_flow40": 0.0}
    if student_enabled(config):
        local_sums[student_label] = 0.0
    local_count = 0

    for start in range(0, len(local_prompts), config.eval_batch_size):
        prompts = local_prompts[start : start + config.eval_batch_size]
        embeds, pooled = encode_prompts(pipe, prompts, accelerator)
        first_global_index = (start * accelerator.num_processes) + accelerator.process_index
        generator = torch.Generator(device=accelerator.device).manual_seed(
            int(config.seed) + 10_000_000 + int(step) * 10_000 + first_global_index
        )
        initial_latents = prepare_initial_latents(
            pipe,
            len(prompts),
            config.resolution,
            embeds.dtype,
            accelerator.device,
            generator,
        )

        activate_adapter(pipe.transformer, "evaluation")
        dpm2_output = sample_sd3(
            pipe, embeds, pooled, config.teacher_num_steps, config.resolution,
            solver="dpm2", deterministic=True, noise_level=config.teacher_noise_level,
            guidance_scale=1.0, initial_latents=initial_latents, decode=True,
        )
        _assert_rollout_schedule(dpm2_output, schedule)
        flow_output = sample_sd3(
            pipe, embeds, pooled, config.teacher_eval_flow_steps, config.resolution,
            solver="flow", deterministic=True, noise_level=config.teacher_noise_level,
            guidance_scale=1.0, initial_latents=initial_latents, decode=True,
        )
        images_by_label = {
            "teacher_dpm2": dpm2_output.images,
            "teacher_flow40": flow_output.images,
        }
        student_images = None
        if student_enabled(config):
            activate_adapter(pipe.transformer, "student_old")
            student_images, _ = sample_student_euler(
                pipe,
                embeds,
                pooled,
                model_timesteps=schedule["student_model_timesteps"],
                start_sigmas=schedule["start_sigmas"],
                end_sigmas=schedule["end_sigmas"],
                resolution=config.resolution,
                initial_latents=initial_latents,
            )
            images_by_label[student_label] = student_images
        scores_by_label = {
            label: score_images(reward_model, images, prompts, config.reward_batch_size)
            for label, images in images_by_label.items()
        }
        for offset, prompt in enumerate(prompts):
            global_index = (start + offset) * accelerator.num_processes + accelerator.process_index
            row = {"index": global_index, "prompt": prompt}
            for label, images in images_by_label.items():
                row[f"{label}_url"] = _save_eval_image(
                    images[offset], label, step, global_index, config, oss_manager
                )
                score = float(scores_by_label[label][offset])
                row[f"{label}_pickscore"] = score
                local_sums[label] += score
            local_rows.append(row)
            local_count += 1
        del dpm2_output, flow_output, student_images, images_by_label, scores_by_label
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    count_tensor = torch.tensor(float(local_count), device=accelerator.device)
    global_count = accelerator.reduce(count_tensor, reduction="sum")
    summary = {}
    for label, value in local_sums.items():
        total = accelerator.reduce(
            torch.tensor(value, device=accelerator.device), reduction="sum"
        )
        summary[label] = float(total / global_count)

    gathered_rows = _flatten_gathered_rows(gather_object(local_rows))
    if accelerator.is_main_process:
        gathered_rows.sort(key=lambda row: int(row["index"]))
        csv_path = Path(config.save_dir) / f"eval_step{step}.csv"
        fieldnames = [
            "index", "prompt",
            "teacher_dpm2_url", "teacher_dpm2_pickscore",
            "teacher_flow40_url", "teacher_flow40_pickscore",
        ]
        if student_enabled(config):
            fieldnames += [f"{student_label}_url", f"{student_label}_pickscore"]
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(gathered_rows)
        with open(
            Path(config.save_dir) / f"eval_step{step}_summary.json", "w", encoding="utf-8"
        ) as handle:
            json.dump(
                {"step": step, "count": int(global_count.item()), **summary},
                handle,
                indent=2,
            )
        LOGGER.info("[Step %d] validation means=%s CSV=%s", step, summary, csv_path)
    accelerator.wait_for_everyone()
    activate_adapter(pipe.transformer, "default")
    return summary
