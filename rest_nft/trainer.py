import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

from .checkpoint import capture_rng, restore_rng, save_checkpoint, load_checkpoint, load_adapters
from .config import validate_config, dmd_enabled
from .core import teacher_old_decay, teacher_ema_decay
from .runtime import (LOGGER, setup_logging, build_pipeline, collect_adapter_params,
                      copy_params, broadcast_adapter_params, resolve_schedule,
                      schedule_as_json, load_prompts, sample_training_epoch)
from .steps import train_teacher_step, train_student_step, train_student_awm_dmd_step
from .validation import validate_three_way
from rest_training.storage import init_oss_manager


def make_optimizers(groups, config):
    names = {'teacher': 'default', 'student': 'student'}
    if dmd_enabled(config):
        names['fake'] = 'fake'
    optimizers = {}
    for name, adapter in names.items():
        prefix = 'dmd_fake' if name == 'fake' else name
        optimizers[name] = torch.optim.AdamW(
            groups[adapter], lr=float(getattr(config, prefix + '_lr')),
            betas=(float(getattr(config, prefix + '_beta1')), float(getattr(config, prefix + '_beta2'))),
            weight_decay=float(getattr(config, prefix + '_weight_decay')), eps=config.adam_epsilon)
    return optimizers


def train_iteration(pipe, optimizers, groups, sample, schedule, config, step, accelerator):
    metrics = {'step': step, **sample['reward_metrics']}
    metrics.update(train_teacher_step(pipe, optimizers['teacher'], groups['default'], sample, schedule, config, accelerator))
    if dmd_enabled(config):
        metrics.update(train_student_awm_dmd_step(
            pipe, optimizers['student'], optimizers['fake'], groups['student'], groups['fake'],
            sample, schedule, config, accelerator))
    else:
        metrics.update(train_student_step(pipe, optimizers['student'], groups['student'], sample, schedule, config, accelerator))
    # Update EMA after all optimizer steps.
    copy_params(groups['default'], groups['old'], teacher_old_decay(step))
    copy_params(groups['default'], groups['evaluation'], teacher_ema_decay(step))
    decay = min(config.student_ema_warmup_rate * step, config.student_ema_decay)
    copy_params(groups['student'], groups['student_old'], decay)
    metrics.update(teacher_old_decay=teacher_old_decay(step), teacher_ema_decay=teacher_ema_decay(step),
                   student_ema_decay=decay, teacher_optimizer_steps=1, student_optimizer_steps=1,
                   fake_optimizer_steps=config.dmd_fake_update_ratio if dmd_enabled(config) else 0)
    if any(not math.isfinite(float(v)) for v in metrics.values() if isinstance(v, (int, float))):
        raise FloatingPointError(f'Non-finite NFT metrics at step {step}')
    return metrics


def guard_output(config, resume_from):
    root = Path(config.save_dir)
    previous = any((root / name).exists() for name in ('resolved_config.json', 'metrics.jsonl', 'checkpoints', 'latest.txt'))
    if previous:
        latest = root / 'latest.txt'
        if not resume_from or not latest.is_file() or Path(latest.read_text().strip()).resolve() != Path(resume_from).resolve():
            raise FileExistsError('Output contains an existing run; use its explicit latest --resume_from or a new --save_dir')
        metrics = root / 'metrics.jsonl'
        if metrics.is_file():
            saved = torch.load(Path(resume_from) / 'training_state.pt', map_location='cpu', weights_only=False)
            for line in metrics.read_text().splitlines():
                if json.loads(line)['step'] > saved['state']['completed_steps']:
                    raise FileExistsError('Output has updates after this checkpoint; resume into a new --save_dir to preserve their history')


def run_loop(pipe, reward_model, train_prompts, validation_prompts, schedule,
             config, groups, optimizers, state, accelerator, fingerprint, oss_manager):
    started = time.time()
    prior_elapsed = state['elapsed_seconds']

    def persist(step):
        # Isolate validation RNG.
        rng = capture_rng()
        try:
            summary = validate_three_way(pipe, validation_prompts, reward_model, schedule, config, step, accelerator, oss_manager)
        finally:
            restore_rng(rng)
        state.update(last_validation_step=step, validation_summary=summary,
                     elapsed_seconds=prior_elapsed + time.time() - started)
        save_checkpoint(pipe.transformer, optimizers, config, state, accelerator, fingerprint)
        LOGGER.info('[Step %d] complete NFT checkpoint and validation', step)

    if state['completed_steps'] == 0 and config.eval_at_start and state['last_validation_step'] < 0:
        persist(0)
    for step in range(state['completed_steps'] + 1, config.max_steps + 1):
        tick = time.time()
        sample = sample_training_epoch(pipe, train_prompts, reward_model, schedule, config, step, accelerator)
        metrics = train_iteration(pipe, optimizers, groups, sample, schedule, config, step, accelerator)
        metrics['step_seconds'] = time.time() - tick
        state['completed_steps'] = step
        if accelerator.is_main_process:
            with (Path(config.save_dir) / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(metrics, sort_keys=True) + '\n')
        LOGGER.info('[Step %d/%d] metrics=%s', step, config.max_steps, metrics)
        del sample
        if step % config.save_every == 0 or step == config.max_steps:
            persist(step)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    LOGGER.info('NFT training complete at step=%d', state['completed_steps'])
    return state


def main(config, *, init_from=None, resume_from=None):
    if init_from and resume_from:
        raise ValueError('init_from and resume_from are mutually exclusive')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    accelerator = Accelerator(mixed_precision=config.mixed_precision)
    validate_config(config, accelerator.num_processes)
    guard_output(config, resume_from)
    set_seed(config.seed, device_specific=True)
    torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.allow_tf32 = config.allow_tf32
    setup_logging(config.save_dir, accelerator)
    train_path = Path(config.prompt_root) / config.prompts / 'train.txt'
    val_path = Path(config.prompt_root) / 'drawbench/test1epoch.txt'
    train_prompts = load_prompts(train_path)
    validation_prompts = load_prompts(val_path)
    if len(train_prompts) < config.num_prompts_per_epoch or not validation_prompts:
        raise ValueError('Not enough training prompts or empty validation prompts')
    if config.eval_prompt_limit:
        validation_prompts = validation_prompts[:config.eval_prompt_limit]
    validation_prompts = validation_prompts[accelerator.process_index::accelerator.num_processes]
    pipe = build_pipeline(config, accelerator)
    groups = collect_adapter_params(pipe.transformer, config)
    for source, target in [('default', 'old'), ('default', 'evaluation'), ('student', 'student_old')]:
        copy_params(groups[source], groups[target])
    if init_from:
        load_adapters(init_from, pipe.transformer, config)
    broadcast_adapter_params(groups)
    schedule = resolve_schedule(pipe, config, accelerator)
    fingerprint = {'prompts': {str(p.relative_to(config.prompt_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (train_path, val_path)},
                   'schedule': schedule_as_json(schedule)}
    optimizers = make_optimizers(groups, config)
    # Restore RNG after initialization.
    from reward_models import PickScore
    reward_model = PickScore().to(accelerator.device).eval()
    reward_model.requires_grad_(False)
    oss_manager = init_oss_manager(config)
    state = {'completed_steps': 0, 'elapsed_seconds': 0.0,
             'last_validation_step': -1, 'validation_summary': {}}
    if resume_from:
        state, rng = load_checkpoint(resume_from, pipe.transformer, optimizers, config, accelerator, fingerprint)
        restore_rng(rng)
    if accelerator.is_main_process:
        for name, data in [('resolved_config.json', vars(config)),
                           ('resolved_timestep_schedule.json', schedule_as_json(schedule))]:
            (Path(config.save_dir) / name).write_text(json.dumps(data, indent=2) + '\n')
    run_loop(pipe, reward_model, train_prompts, validation_prompts, schedule, config,
             groups, optimizers, state, accelerator, fingerprint, oss_manager)
    accelerator.wait_for_everyone()
    accelerator.end_training()
