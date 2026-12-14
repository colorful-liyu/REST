import logging
import torch
logger = logging.getLogger(__name__)
DTYPE_MAP = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
LORA_TARGET_MODULES = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out", "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]

def adapter_host(model):
    if hasattr(model, "disable_adapter"):
        return model
    if hasattr(model, "module") and hasattr(model.module, "disable_adapter"):
        return model.module
    raise AttributeError("Transformer does not expose PEFT adapter controls")

def set_adapter(model, name):
    adapter_host(model).set_adapter(name)

def sync_lagged_params(source, target):
    for s, t in zip(source, target, strict=True):
        t.data.copy_(s.detach().data)

def update_lagged_params(source, target, step, decay, warmup_rate):
    # Linear EMA warmup.
    if decay is None:
        mix = 0.0
    elif warmup_rate is None:
        mix = decay
    else:
        mix = min(warmup_rate * step, decay)
    for s, t in zip(source, target, strict=True):
        t.data.mul_(mix).add_(s.detach().data, alpha=1.0 - mix)

def model_forward(model, sample, timestep, prompt_embeds, pooled_embeds, accelerator):
    with accelerator.autocast():
        out = model(
            hidden_states=sample,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
    return out.float()

def derive_local_sizes(config, num_processes):
    # Shard global prompt counts.
    if config.num_prompts_per_epoch % num_processes != 0:
        raise ValueError(
            f"num_prompts_per_epoch={config.num_prompts_per_epoch} must be divisible by "
            f"num_processes={num_processes}"
        )
    prompts_local = config.num_prompts_per_epoch // num_processes
    samples_local = prompts_local * config.num_samples_per_prompt
    if samples_local % config.sampling_batch_size != 0:
        raise ValueError(
            f"local samples per epoch ({samples_local}) must be divisible by "
            f"sampling_batch_size={config.sampling_batch_size}"
        )
    loss_samples_local = samples_local * config.num_loss_targets_per_sample
    optim_steps = config.num_optim_steps_per_epoch
    if loss_samples_local % (config.loss_batch_size * optim_steps) != 0:
        raise ValueError(
            f"local loss samples per epoch ({loss_samples_local}) must be divisible by "
            f"loss_batch_size × num_optim_steps_per_epoch = "
            f"{config.loss_batch_size} × {optim_steps}"
        )
    if config.loss_batch_size % config.num_loss_targets_per_sample != 0:
        raise ValueError(
            f"loss_batch_size={config.loss_batch_size} must be divisible by "
            f"num_loss_targets_per_sample={config.num_loss_targets_per_sample}"
        )
    grad_accum = loss_samples_local // (config.loss_batch_size * optim_steps)
    return prompts_local, samples_local, grad_accum

def _activate_trainable_adapter(model, adapter_name, params):
    # Restore trainable LoRA flags.
    adapter_host(model).set_adapter(adapter_name)
    disabled = [index for index, param in enumerate(params) if not param.requires_grad]
    if disabled:
        raise RuntimeError(
            f"Adapter {adapter_name!r} still has {len(disabled)}/{len(params)} "
            f"tracked parameters with requires_grad=False; examples={disabled[:5]}"
        )

def manual_grad_allreduce(params, num_processes):
    # Average gradients across ranks.
    if num_processes <= 1:
        return
    import torch.distributed as dist
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= num_processes

def broadcast_param_groups_from_rank0(label, num_processes, **param_groups):
    if num_processes <= 1:
        return
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        logger.info(f"[ParamBroadcast][{label}] skipped because torch.distributed is not initialized")
        return
    with torch.no_grad():
        for group_name, params in param_groups.items():
            for p in params:
                dist.broadcast(p.data, src=0)
            logger.info(f"[ParamBroadcast][{label}] synced {group_name} params from rank0: tensors={len(params)}")
    dist.barrier()

def build_pipeline_dual(config, accelerator):
    from diffusers import StableDiffusion3Pipeline
    from peft import LoraConfig, get_peft_model
    pipe = StableDiffusion3Pipeline.from_pretrained(config.model_name)
    pipe.set_progress_bar_config(disable=True)

    for m in [pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3, pipe.transformer]:
        m.requires_grad_(False)

    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=LORA_TARGET_MODULES,
    )
    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.add_adapter("old", lora_config)
    pipe.transformer.add_adapter("evaluation", lora_config)
    pipe.transformer.add_adapter("student", lora_config)
    pipe.transformer.add_adapter("student_old", lora_config)
    pipe.transformer.add_adapter("fake", lora_config)

    dtype = DTYPE_MAP[str(config.mixed_precision)]
    pipe.transformer.to(dtype)
    pipe.vae.to(dtype)
    pipe.text_encoder.to(dtype)
    pipe.text_encoder_2.to(dtype)
    pipe.text_encoder_3.to(dtype)

    pipe.to(accelerator.device)
    return pipe

def collect_params(model):
    groups = {}
    for name in ("default", "old", "evaluation", "student", "student_old", "fake"):
        set_adapter(model, name)
        groups[name] = [p for p in model.parameters() if p.requires_grad]
    set_adapter(model, "default")
    return groups


def backward(loss, accelerator):
    if accelerator.scaler is None:
        loss.backward()
    else:
        accelerator.scaler.scale(loss).backward()


def optimizer_step(model, name, params, optimizer, accelerator, world_size, max_grad_norm):
    if accelerator.scaler is not None:
        accelerator.scaler.unscale_(optimizer)
    manual_grad_allreduce(params, world_size)
    before = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    _activate_trainable_adapter(model, name, params)
    if accelerator.scaler is None:
        optimizer.step()
    else:
        accelerator.scaler.step(optimizer)
        accelerator.scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(before)
