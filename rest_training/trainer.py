from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import random
import time

import torch
from .checkpoint import load_adapters, load_checkpoint, restore_rng, save_checkpoint
from .config import ROOT
from .losses import compute_loss, compute_student_loss_single, compute_dmd_fake_loss, compute_dmd_generator_loss
from .runtime import (build_pipeline_dual, collect_params, set_adapter, sync_lagged_params,
                      update_lagged_params, broadcast_param_groups_from_rank0, derive_local_sizes,
                      _activate_trainable_adapter, backward, optimizer_step)
from .sampling import (sample_epoch_dual, sample_timesteps, compute_student_columns,
                       align_dmd_timesteps_to_teacher, _set_teacher_rollout_timesteps)

logger = logging.getLogger(__name__)


def train_teacher(model, optimizer, params, latents, embeds, pooled, advantages,
                  timesteps, config, accelerator, generator=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    bs = config.loss_batch_size
    if len(latents) % bs:
        raise ValueError('Teacher loss batches must be complete')
    accumulation = len(latents) // bs
    totals = defaultdict(float)
    for i in range(0, len(latents), bs):
        loss, metrics = compute_loss(model, latents[i:i+bs], embeds[i:i+bs], pooled[i:i+bs],
                                     advantages[i:i+bs], timesteps[i:i+bs], config, accelerator, generator)
        _activate_trainable_adapter(model, 'default', params)
        backward(loss / accumulation, accelerator)
        for name, value in metrics.items():
            totals[name] += value / accumulation
    totals['grad_norm'] = optimizer_step(model, 'default', params, optimizer, accelerator,
                                         accelerator.num_processes, config.max_grad_norm)
    return dict(totals)


def stratified_indices(total, repeats, batch_size, device, generator):
    if total % repeats or total % batch_size:
        raise ValueError('DMD stratification requires complete prompt groups and loss batches')
    ordered = []
    for repeat in torch.randperm(repeats, device=device, generator=generator):
        prompts = torch.randperm(total // repeats, device=device, generator=generator)
        ordered.append(prompts * repeats + repeat)
    return list(torch.cat(ordered).split(batch_size))


def train_student(model, optimizers, params, trajectory, times, pairs, embeds, pooled,
                  negative_embeds, negative_pooled, advantages, config, accelerator,
                  generator=None, dmd_columns=None):
    model.train()
    totals, counts = defaultdict(float), defaultdict(int)
    def record(metrics, prefix=''):
        for key, value in metrics.items():
            totals[prefix + key] += value
            counts[prefix + key] += 1
    mixed = config.student_mode == 'awm_dmd_traj'
    if mixed:
        dmd_bs = config.dmd_loss_batch_size
        batches = stratified_indices(len(embeds), config.num_samples_per_prompt, dmd_bs,
                                     embeds.device, generator)
        if len(batches) != config.dmd_fake_update_ratio:
            raise ValueError('Fake update ratio must equal local trajectory batches')
        for indices in batches:
            optimizers['fake'].zero_grad(set_to_none=True)
            loss, metrics = compute_dmd_fake_loss(
                model, embeds[indices], pooled[indices], negative_embeds, negative_pooled,
                config, accelerator, generator, traj_latents=trajectory[indices],
                traj_timesteps=times, aligned_columns=dmd_columns)
            _activate_trainable_adapter(model, 'fake', params['fake'])
            backward(loss, accelerator)
            metrics['fake_grad_norm'] = optimizer_step(model, 'fake', params['fake'], optimizers['fake'],
                                                       accelerator, accelerator.num_processes, config.max_grad_norm)
            record(metrics)
    optimizers['student'].zero_grad(set_to_none=True)
    bs = config.loss_batch_size
    if len(embeds) % bs or not pairs:
        raise ValueError('AWM requires complete trajectory batches and distinct source columns')
    accumulation = len(embeds) // bs * len(pairs)
    weight = config.amd_loss_weight if mixed else 1.0
    for i in range(0, len(embeds), bs):
        for col, next_col in pairs:
            loss, metrics = compute_student_loss_single(
                model, trajectory[i:i+bs], times, col, next_col,
                embeds[i:i+bs], pooled[i:i+bs], advantages[i:i+bs], config, accelerator)
            _activate_trainable_adapter(model, 'student', params['student'])
            backward(loss * (weight / accumulation), accelerator)
            record(metrics, 'awm_')
    if mixed:
        batches = stratified_indices(len(embeds), config.num_samples_per_prompt,
                                     config.dmd_loss_batch_size, embeds.device, generator)
        for indices in batches:
            loss, metrics = compute_dmd_generator_loss(
                model, embeds[indices], pooled[indices], negative_embeds, negative_pooled,
                config, accelerator, generator, traj_latents=trajectory[indices],
                traj_timesteps=times, aligned_columns=dmd_columns)
            _activate_trainable_adapter(model, 'student', params['student'])
            backward(loss * (config.dmd_loss_weight / len(batches)), accelerator)
            record(metrics, 'dmd_')
    norm = optimizer_step(model, 'student', params['student'], optimizers['student'], accelerator,
                          accelerator.num_processes, config.max_grad_norm)
    metrics = {key: value / counts[key] for key, value in totals.items()}
    metrics.update(grad_norm=norm, student_optimizer_steps=1,
                   fake_optimizer_steps=config.dmd_fake_update_ratio if mixed else 0)
    return metrics


def update_emas(params, config, completed_steps):
    after_step = getattr(config, 'teacher_ema_increase_after_step', None)
    increased = after_step is not None and completed_steps > after_step
    old_decay = config.teacher_ema_increased_decay if increased else config.ema_decay
    eval_decay = config.teacher_ema_increased_decay if increased else config.eval_ema_decay
    old_warmup = None if increased else config.ema_warmup_rate
    eval_warmup = None if increased else config.eval_ema_warmup_rate
    update_lagged_params(params['default'], params['old'], completed_steps,
                         old_decay, old_warmup)
    update_lagged_params(params['default'], params['evaluation'], completed_steps,
                         eval_decay, eval_warmup)
    update_lagged_params(params['student'], params['student_old'], completed_steps,
                         config.student_ema_decay, config.student_ema_warmup_rate)
    def effective_decay(decay, warmup):
        return 0.0 if decay is None else decay if warmup is None else min(warmup * completed_steps, decay)
    return {'old_ema_decay': effective_decay(old_decay, old_warmup),
            'evaluation_ema_decay': effective_decay(eval_decay, eval_warmup)}


def run_until_complete(state, maximum, validation_interval, train_step, validate_and_save):
    while True:
        step = state['completed_steps']
        if (step % validation_interval == 0 or step == maximum) and state['last_validation_step'] != step:
            validate_and_save(state)
        if step >= maximum:
            return
        train_step(state)
        state['completed_steps'] += 1


def _load_prompts(config, accelerator, prompts_local):
    root = Path(config.prompt_root)
    if not root.is_absolute():
        root = ROOT / root
    files = {'train': root / config.prompts / 'train.txt', 'validation': root / 'drawbench' / 'test1epoch.txt'}
    def read(path):
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    prompts, validation = read(files['train']), read(files['validation'])
    size = config.teacher_holdout_size
    if size < 0 or size >= len(prompts) or (size and size < accelerator.num_processes):
        raise ValueError('Holdout size must leave training prompts and give each rank a validation prompt')
    indices = set(random.Random(config.seed + 100003).sample(range(len(prompts)), size))
    train = [prompt for i, prompt in enumerate(prompts) if i not in indices]
    holdout = [prompt for i, prompt in enumerate(prompts) if i in indices]
    rank, world = accelerator.process_index, accelerator.num_processes
    if len(validation) % world or len(validation) < world:
        raise ValueError('DrawBench validation must divide evenly across ranks')
    if len(train[rank::world]) < prompts_local:
        raise ValueError('Not enough training prompts after holdout and rank sharding')
    fingerprint = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    return train[rank::world], validation[rank::world], holdout[rank::world], fingerprint


def main(config, resume=None, init_from=None):
    if resume and init_from:
        raise ValueError('--resume and --init_from are mutually exclusive')
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from .validation import validate_dual
    accelerator = Accelerator(mixed_precision=config.mixed_precision,
                              log_with='wandb' if config.wandb_project else None)
    save_dir = Path(config.save_dir)
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    if not resume and (save_dir / 'checkpoints').exists() and any((save_dir / 'checkpoints').iterdir()):
        raise ValueError('Output already contains checkpoints; choose another save_dir or explicit --resume')
    save_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(save_dir / f'train_rank{accelerator.process_index}.log')])
    if config.wandb_project:
        accelerator.init_trackers(config.wandb_project, config={'training_config': json.dumps(vars(config))})
    prompts_local, samples_local, _ = derive_local_sizes(config, accelerator.num_processes)
    if samples_local % config.loss_batch_size:
        raise ValueError('Local Student trajectory count must divide loss_batch_size')
    if config.student_mode == 'awm_dmd_traj' and (samples_local % config.dmd_loss_batch_size or
            samples_local // config.dmd_loss_batch_size != config.dmd_fake_update_ratio):
        raise ValueError('4-step reproduction requires six complete local Fake/DMD batches (use 8 workers)')
    set_seed(config.seed, device_specific=True)
    pipe = build_pipeline_dual(config, accelerator)
    model = pipe.transformer
    params = collect_params(model)
    broadcast_param_groups_from_rank0('initialization', accelerator.num_processes, **params)
    sync_lagged_params(params['default'], params['old'])
    sync_lagged_params(params['default'], params['evaluation'])
    sync_lagged_params(params['student'], params['student_old'])
    optimizers = {
        'teacher': torch.optim.AdamW(params['default'], lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay),
        'student': torch.optim.AdamW(params['student'], lr=getattr(config, 'student_lr', config.lr), betas=(config.beta1, config.beta2), weight_decay=config.weight_decay),
    }
    if config.student_mode == 'awm_dmd_traj':
        optimizers['fake'] = torch.optim.AdamW(params['fake'], lr=config.dmd_fake_lr,
                                              betas=(config.dmd_fake_beta1, config.dmd_fake_beta2), weight_decay=config.dmd_fake_weight_decay)
    train_prompts, validation_prompts, holdout, fingerprint = _load_prompts(config, accelerator, prompts_local)
    random.seed(accelerator.process_index)
    torch.manual_seed(accelerator.process_index)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(accelerator.process_index)
    prompt_rng = random.Random(config.seed * 100000 + accelerator.process_index)
    import reward_models
    def rewards(names):
        names = [names] if isinstance(names, str) else names
        return [(name, getattr(reward_models, name)().to(accelerator.device).eval()) for name in names]
    reward_fns = rewards(config.rewards)
    validation_rewards = rewards(getattr(config, 'validation_rewards', config.rewards))
    with torch.no_grad(), accelerator.autocast():
        negative_embeds, _, negative_pooled, _ = pipe.encode_prompt([''], prompt_2=None, prompt_3=None,
                                                                   do_classifier_free_guidance=False)
    teacher_times = _set_teacher_rollout_timesteps(pipe.scheduler, config.num_train_inference_steps, pipe.device, config)
    pairs = compute_student_columns(pipe.scheduler, config.student_num_steps, teacher_times, config.student_timesteps)
    if any(a >= b for a, b in pairs):
        raise ValueError('Student anchors map to duplicate/reversed Teacher states')
    dmd_columns = None
    if config.student_mode == 'awm_dmd_traj':
        dmd_columns, _ = align_dmd_timesteps_to_teacher(teacher_times, config.dmd_target_timesteps)
        if dmd_columns != [pair[0] for pair in pairs]:
            raise ValueError('4-step DMD and AWM must share the same Teacher source states')
    logger.info('Student matched timesteps: %s', [float(teacher_times[a]) for a, _ in pairs])
    from .storage import init_oss_manager
    oss = init_oss_manager(config)
    state = {'completed_steps': 0, 'total_train_seconds': 0.0, 'last_validation_step': None}
    if resume:
        state, rng = load_checkpoint(resume, model, optimizers, config, accelerator, fingerprint)
        restore_rng(rng, prompt_rng)
    elif init_from:
        load_adapters(init_from, model, require_fake=config.student_mode == 'awm_dmd_traj')
    if accelerator.is_main_process:
        (save_dir / 'resolved_config.json').write_text(json.dumps(vars(config), indent=2))

    def validate_and_save(current):
        model.eval()
        metrics = validate_dual(pipe, validation_prompts, config, current['completed_steps'], validation_rewards,
                                accelerator, oss, save_dir, holdout)
        current['last_validation_step'] = current['completed_steps']
        save_checkpoint(save_dir, model, optimizers, config, current, prompt_rng, accelerator, fingerprint)
        logger.info('Completed validation/checkpoint at step %d: %s', current['completed_steps'], json.dumps(metrics))

    def train_step(current):
        step = current['completed_steps']
        started = time.monotonic()
        generator = torch.Generator(device=accelerator.device).manual_seed(config.seed * 1000000 + step * 1000 + accelerator.process_index)
        prompts = prompt_rng.sample(train_prompts, prompts_local)
        model.eval()
        set_adapter(model, 'old')
        with torch.no_grad():
            x0, trajectory, times, embeds, pooled, advantages, sample_metrics = sample_epoch_dual(
                pipe, prompts, negative_embeds, negative_pooled, reward_fns, config, accelerator, generator)
        teacher_rng = torch.Generator(device=accelerator.device).manual_seed(config.seed * 2000000 + step * 1000 + accelerator.process_index)
        k = config.num_loss_targets_per_sample
        teacher_times = sample_timesteps(pipe.scheduler, config, samples_local, k, accelerator.device, teacher_rng)
        teacher_metrics = train_teacher(model, optimizers['teacher'], params['default'],
                                        x0.repeat_interleave(k, 0), embeds.repeat_interleave(k, 0), pooled.repeat_interleave(k, 0),
                                        advantages.repeat_interleave(k, 0), teacher_times, config, accelerator, teacher_rng)
        student_metrics = train_student(model, optimizers, params, trajectory, times, pairs, embeds, pooled,
                                        negative_embeds, negative_pooled, advantages, config, accelerator, generator, dmd_columns)
        teacher_metrics.update(update_emas(params, config, step + 1))
        current['total_train_seconds'] += time.monotonic() - started
        metrics = {'step': step + 1, 'teacher': teacher_metrics, 'student': student_metrics, 'sampling': sample_metrics}
        logger.info('Training update: %s', json.dumps(metrics))
        if accelerator.is_main_process:
            with (save_dir / 'train_metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(metrics) + '\n')
        accelerator.log({**{f'teacher/{key}': value for key, value in teacher_metrics.items()},
                         **{f'student/{key}': value for key, value in student_metrics.items()}}, step=step+1)

    run_until_complete(state, config.max_train_steps, config.eval_every_n_epochs, train_step, validate_and_save)
    accelerator.wait_for_everyone()
    accelerator.end_training()
