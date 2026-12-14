import logging
import sys
from pathlib import Path
import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline
from peft import LoraConfig, get_peft_model
from .config import adapter_directories, dmd_enabled, student_enabled
from .core import aligned_student_schedule
from .sampling import sample_sd3

LOGGER = logging.getLogger("rest_nft")
LORA_TARGET_MODULES = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj",
    "attn.to_add_out", "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]

def setup_logging(save_dir, accelerator):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.INFO)
    formatter = logging.Formatter(
        f"%(asctime)s | rank={accelerator.process_index} | %(levelname)s | %(message)s"
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    LOGGER.addHandler(stream)
    if accelerator.is_main_process:
        file_handler = logging.FileHandler(Path(save_dir) / "log.txt", encoding="utf-8")
        file_handler.setFormatter(formatter)
        LOGGER.addHandler(file_handler)

def adapter_host(model):
    if hasattr(model, "set_adapter"):
        return model
    if hasattr(model, "module") and hasattr(model.module, "set_adapter"):
        return model.module
    raise TypeError("Model does not expose PEFT adapters")

def activate_adapter(model, name, expected_params=None):
    adapter_host(model).set_adapter(name)
    if expected_params is not None:
        disabled = [index for index, param in enumerate(expected_params) if not param.requires_grad]
        if disabled:
            raise RuntimeError(
                f"Adapter {name} has {len(disabled)} tracked tensors disabled; examples={disabled[:5]}"
            )

def collect_adapter_params(model, config):
    result = {}
    for name in adapter_directories(config):
        activate_adapter(model, name)
        result[name] = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not result[name]:
            raise RuntimeError(f"Adapter {name} has no parameters")
    activate_adapter(model, "default")
    counts = {name: sum(param.numel() for param in params) for name, params in result.items()}
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"Adapter parameter counts differ: {counts}")
    return result

def copy_params(source, target, decay=0.0):
    with torch.no_grad():
        for source_param, target_param in zip(source, target, strict=True):
            target_param.data.mul_(decay).add_(source_param.detach().data, alpha=1.0 - decay)

def broadcast_adapter_params(param_groups):
    if not dist.is_available() or not dist.is_initialized():
        return
    with torch.no_grad():
        for params in param_groups.values():
            for parameter in params:
                dist.broadcast(parameter.data, src=0)
    dist.barrier()

def manual_grad_allreduce(params, world_size):
    if world_size <= 1:
        return
    for parameter in params:
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(world_size)

def build_pipeline(config, accelerator):
    pipe = StableDiffusion3Pipeline.from_pretrained(config.model_name)
    pipe.set_progress_bar_config(disable=True)
    for module in (
        pipe.vae, pipe.text_encoder, pipe.text_encoder_2,
        pipe.text_encoder_3, pipe.transformer,
    ):
        module.requires_grad_(False)

    lora_config = LoraConfig(
        r=int(config.lora_rank),
        lora_alpha=int(config.lora_alpha),
        init_lora_weights="gaussian",
        target_modules=LORA_TARGET_MODULES,
    )
    transformer = get_peft_model(pipe.transformer, lora_config)
    # Preserve rollout RNG.
    transformer.add_adapter("old", lora_config)
    cpu_rng_after_nft_adapters = torch.get_rng_state()
    cuda_rng_after_nft_adapters = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    for name in adapter_directories(config):
        if name not in ("default", "old", "fake"):
            transformer.add_adapter(name, lora_config)
    if dmd_enabled(config):
        transformer.add_adapter("fake", lora_config)
    torch.set_rng_state(cpu_rng_after_nft_adapters)
    if cuda_rng_after_nft_adapters is not None:
        torch.cuda.set_rng_state_all(cuda_rng_after_nft_adapters)
    # Checkpoint activations to limit memory.
    if bool(getattr(config, "gradient_checkpointing", True)):
        transformer.get_base_model().enable_gradient_checkpointing()
        LOGGER.info("Enabled SD3 transformer gradient checkpointing")
    pipe.transformer = transformer

    inference_dtype = {
        "no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
    }[str(config.mixed_precision)]
    # Keep VAE and LoRA in fp32.
    pipe.vae.to(accelerator.device, dtype=torch.float32)
    pipe.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipe.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipe.text_encoder_3.to(accelerator.device, dtype=inference_dtype)
    pipe.transformer.to(accelerator.device)
    for name, parameter in pipe.transformer.named_parameters():
        if "lora_" not in name:
            parameter.data = parameter.data.to(inference_dtype)
    pipe._nft_rest_inference_dtype = inference_dtype
    return pipe

def resolve_schedule(pipe, config, accelerator):
    teacher_scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    teacher_scheduler.set_timesteps(config.teacher_num_steps, device=accelerator.device)
    student_scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    student_scheduler.set_timesteps(config.student_num_steps, device=accelerator.device)
    teacher_timesteps = teacher_scheduler.timesteps.detach().float()
    teacher_sigmas = teacher_scheduler.sigmas.detach().float()
    native_timesteps = student_scheduler.timesteps.detach().float()
    requested_timesteps = torch.as_tensor(
        getattr(config, "student_timesteps", native_timesteps),
        device=accelerator.device,
        dtype=torch.float32,
    )
    if requested_timesteps.numel() != int(config.student_num_steps):
        raise ValueError(
            f"student_timesteps has {requested_timesteps.numel()} entries, "
            f"expected {config.student_num_steps}"
        )
    schedule = aligned_student_schedule(
        teacher_timesteps, teacher_sigmas, requested_timesteps
    )
    schedule["scheduler_native_student_timesteps"] = native_timesteps
    schedule["requested_student_timesteps"] = requested_timesteps
    schedule["teacher_timesteps"] = teacher_timesteps
    schedule["teacher_model_timesteps"] = (teacher_sigmas[:-1] * 1000).to(torch.long)
    schedule["teacher_sigmas"] = teacher_sigmas
    schedule["student_model_timesteps"] = schedule["teacher_model_timesteps"][schedule["columns"]]
    schedule["student_sigmas"] = torch.cat(
        [schedule["start_sigmas"], schedule["end_sigmas"][-1:]], dim=0
    )
    if dmd_enabled(config):
        targets = torch.as_tensor(
            config.dmd_target_timesteps,
            device=accelerator.device,
            dtype=torch.float32,
        )
        dmd_columns = torch.stack([
            (schedule["teacher_model_timesteps"].float() - target).abs().argmin()
            for target in targets
        ]).long()
        if torch.unique(dmd_columns).numel() != dmd_columns.numel():
            raise ValueError(f"DMD targets map to duplicate Teacher columns: {dmd_columns.tolist()}")
        if not torch.equal(dmd_columns, schedule["columns"]):
            raise ValueError(
                "AWM and DMD must resolve to the same Teacher columns: "
                f"AWM={schedule['columns'].tolist()} DMD={dmd_columns.tolist()}"
            )
        schedule["dmd_target_timesteps"] = targets
        schedule["dmd_target_columns"] = dmd_columns
    return schedule

def schedule_as_json(schedule):
    keys = (
        "columns", "end_columns", "native_student_timesteps", "matched_timesteps",
        "student_model_timesteps", "start_sigmas", "end_sigmas", "widths",
        "teacher_timesteps", "teacher_model_timesteps", "teacher_sigmas", "student_sigmas",
        "scheduler_native_student_timesteps", "requested_student_timesteps",
    )
    result = {
        key: [float(value) for value in schedule[key].detach().cpu().tolist()]
        for key in keys
    }
    for key in ("columns", "end_columns", "student_model_timesteps", "teacher_model_timesteps"):
        result[key] = [int(value) for value in schedule[key].detach().cpu().tolist()]
    for key in ("dmd_target_timesteps", "dmd_target_columns"):
        if key in schedule:
            values = schedule[key].detach().cpu().tolist()
            result[key] = [int(value) if key.endswith("columns") else float(value) for value in values]
    return result

def load_prompts(path):
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]

def distributed_k_repeat_prompts(prompts, config, step, accelerator):
    generator = torch.Generator(device="cpu").manual_seed(int(config.seed) + int(step))
    selected = torch.randperm(len(prompts), generator=generator)[
        : config.num_prompts_per_epoch
    ].tolist()
    repeated = [index for index in selected for _ in range(config.num_samples_per_prompt)]
    order = torch.randperm(len(repeated), generator=generator).tolist()
    shuffled = [repeated[index] for index in order]
    local_size = len(shuffled) // accelerator.num_processes
    start = accelerator.process_index * local_size
    return [prompts[index] for index in shuffled[start : start + local_size]]

@torch.no_grad()
def encode_prompts(pipe, prompts, accelerator):
    with accelerator.autocast():
        prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
            prompt=prompts,
            prompt_2=None,
            prompt_3=None,
            do_classifier_free_guidance=False,
            max_sequence_length=128,
        )
    return prompt_embeds, pooled_embeds

@torch.no_grad()
def score_images(reward_model, images, prompts, batch_size):
    chunks = []
    for start in range(0, len(prompts), batch_size):
        chunks.append(reward_model(images[start : start + batch_size], prompts[start : start + batch_size]))
    return torch.cat(chunks).float()

def compute_prompt_advantages(local_rewards, local_prompt_ids, accelerator):
    gathered_rewards = accelerator.gather(local_rewards.detach()).float()
    gathered_ids = accelerator.gather(local_prompt_ids.detach()).cpu()
    keys = [tuple(int(token) for token in row.tolist()) for row in gathered_ids]
    rewards_cpu = gathered_rewards.cpu()
    grouped = {}
    for key, reward in zip(keys, rewards_cpu):
        grouped.setdefault(key, []).append(float(reward))
    means = {key: sum(values) / len(values) for key, values in grouped.items()}
    global_std = rewards_cpu.std(correction=0) + 1e-4
    advantages = torch.tensor(
        [(float(reward) - means[key]) / float(global_std) for key, reward in zip(keys, rewards_cpu)],
        dtype=torch.float32,
        device=local_rewards.device,
    )
    local_count = local_rewards.shape[0]
    start = accelerator.process_index * local_count
    local_advantages = advantages[start : start + local_count]
    metrics = {
        "reward_mean": float(rewards_cpu.mean()),
        "reward_std": float(rewards_cpu.std(correction=0)),
        "advantage_abs_mean": float(advantages.abs().mean()),
        "prompt_group_count": len(grouped),
    }
    return local_advantages, metrics

def _assert_rollout_schedule(output, schedule):
    if not torch.allclose(
        output.scheduler_timesteps.float(), schedule["teacher_timesteps"].float(), atol=0, rtol=0
    ):
        raise RuntimeError(
            "Rollout scheduler timesteps changed after resolution: "
            f"rollout={output.scheduler_timesteps.tolist()} "
            f"resolved={schedule['teacher_timesteps'].tolist()}"
        )
    if not torch.equal(output.model_timesteps, schedule["teacher_model_timesteps"]):
        raise RuntimeError(
            "Rollout model timesteps changed after resolution: "
            f"rollout={output.model_timesteps.tolist()} "
            f"resolved={schedule['teacher_model_timesteps'].tolist()}"
        )
    if not torch.allclose(output.sigmas, schedule["teacher_sigmas"], atol=0, rtol=0):
        raise RuntimeError("Rollout sigmas changed after resolution")

def sample_training_epoch(pipe, all_train_prompts, reward_model, schedule, config, step, accelerator):
    local_prompts = distributed_k_repeat_prompts(all_train_prompts, config, step - 1, accelerator)
    trajectories = []
    final_latents = []
    prompt_embeddings = []
    pooled_embeddings = []
    prompt_id_batches = []
    rewards = []
    activate_adapter(pipe.transformer, "old")
    pipe.transformer.eval()

    for start in range(0, len(local_prompts), config.sampling_batch_size):
        batch_prompts = local_prompts[start : start + config.sampling_batch_size]
        embeds, pooled = encode_prompts(pipe, batch_prompts, accelerator)
        with torch.no_grad():
            output = sample_sd3(
                pipe,
                embeds,
                pooled,
                num_inference_steps=config.teacher_num_steps,
                resolution=config.resolution,
                solver=config.teacher_solver,
                deterministic=config.teacher_deterministic,
                noise_level=config.teacher_noise_level,
                guidance_scale=config.teacher_guidance_scale,
                decode=True,
            )
        _assert_rollout_schedule(output, schedule)
        batch_rewards = score_images(
            reward_model, output.images, batch_prompts, config.reward_batch_size
        )
        prompt_ids = pipe.tokenizer(
            batch_prompts,
            padding="max_length",
            max_length=256,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(accelerator.device)
        trajectories.append(output.trajectory.detach())
        final_latents.append(output.trajectory[:, -1].detach())
        prompt_embeddings.append(embeds.detach())
        pooled_embeddings.append(pooled.detach())
        prompt_id_batches.append(prompt_ids)
        rewards.append(batch_rewards.detach())
        del output

    trajectory = torch.cat(trajectories, dim=0)
    x0 = torch.cat(final_latents, dim=0)
    embeds = torch.cat(prompt_embeddings, dim=0)
    pooled = torch.cat(pooled_embeddings, dim=0)
    prompt_ids = torch.cat(prompt_id_batches, dim=0)
    reward_values = torch.cat(rewards, dim=0)
    advantages, reward_metrics = compute_prompt_advantages(
        reward_values, prompt_ids, accelerator
    )
    LOGGER.info(
        "[Step %d] rollout local=%d trajectory=%s reward=%s",
        step, len(local_prompts), tuple(trajectory.shape), reward_metrics,
    )
    return {
        "step": int(step),
        "trajectory": trajectory,
        "x0": x0,
        "embeds": embeds,
        "pooled": pooled,
        "advantages": advantages,
        "prompts": local_prompts,
        "reward_metrics": reward_metrics,
    }

def _forward(model, latents, timesteps, embeds, pooled):
    return model(
        hidden_states=latents,
        timestep=timesteps,
        encoder_hidden_states=embeds,
        pooled_projections=pooled,
        return_dict=False,
    )[0]

def _reduce_metric_totals(totals, count, accelerator):
    result = {}
    for name, total in totals.items():
        value = torch.tensor(total / max(count, 1), device=accelerator.device)
        result[name] = float(accelerator.reduce(value, reduction="mean"))
    return result
