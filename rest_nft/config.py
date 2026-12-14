import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIRS = {'default': 'lora', 'old': 'lora_old', 'evaluation': 'lora_ema',
                'student': 'lora_student', 'student_old': 'lora_student_old'}
DEFAULTS = {
    'model_name': 'stabilityai/stable-diffusion-3.5-medium',
    'mixed_precision': 'bf16', 'seed': 100, 'expected_world_size': 8,
    'allow_tf32': True, 'gradient_checkpointing': True,
    'prompts': 'pickscore', 'prompt_root': 'prompts', 'resolution': 512,
    'num_prompts_per_epoch': 48, 'num_samples_per_prompt': 24,
    'sampling_batch_size': 9, 'reward_batch_size': 9, 'eval_batch_size': 8,
    'eval_prompt_limit': 0, 'eval_at_start': False,
    'teacher_num_steps': 10, 'teacher_eval_flow_steps': 40,
    'teacher_solver': 'dpm2', 'teacher_deterministic': True,
    'teacher_guidance_scale': 1.0, 'teacher_noise_level': 0.7,
    'teacher_train_timesteps': 9, 'teacher_micro_batch_size': 9,
    'nft_interpolation_beta': 1.0, 'teacher_adv_clip': 5.0,
    'teacher_kl_to_base': 1e-4, 'teacher_lr': 3e-4, 'teacher_beta1': 0.9,
    'teacher_beta2': 0.999, 'teacher_weight_decay': 1e-4,
    'student_mode': 'awm', 'student_num_steps': 8,
    'student_lr': 3e-4, 'student_beta1': 0.9, 'student_beta2': 0.99,
    'student_weight_decay': 1e-4, 'student_reward_multiplier': 1.0,
    'student_adv_clip': 1.0, 'student_adv_shift': 0.5,
    'student_kl_to_old': 0.2, 'student_kl_to_teacher': 0.0,
    'student_ema_decay': 0.9, 'student_ema_warmup_rate': 0.01,
    'loss_batch_size': 24, 'lora_rank': 32, 'lora_alpha': 64,
    'adam_epsilon': 1e-8, 'max_grad_norm': 1.0,
    'max_steps': 1500, 'save_every': 100, 'eval_every': 100,
    'eval_oss_prefix': None, 'evaluation': {},
    'amd_loss_weight': 1.0, 'dmd_loss_weight': 3.0,
    'dmd_num_inference_steps': 4, 'dmd_teacher_source_timestep': 500.0,
    'dmd_random_stop_idx': False, 'dmd_loss_batch_size': 24,
    'dmd_fake_update_ratio': 6, 'dmd_min_step': 20.0, 'dmd_max_step': 980.0,
    'dmd_fake_min_step': 0.0, 'dmd_fake_max_step': 999.0,
    'dmd_fake_timestep_sampling': 'logit_normal', 'dmd_fake_logit_mean': 0.0,
    'dmd_fake_logit_std': 1.0, 'dmd_generator_timestep_sampling': 'uniform',
    'dmd_fake_loss_weighting': 'sd3', 'dmd_use_shifted_sigma_table': True,
    'dmd_scheduler_shift': 3.0, 'dmd_real_adapter': 'old',
    'dmd_real_guidance_scale': 1.0, 'dmd_fake_guidance_scale': 1.0,
    'dmd_generator_guidance_scale': 1.0, 'dmd_gradient_normalization': True,
    'dmd_fake_lr': 3e-5, 'dmd_fake_beta1': 0.9, 'dmd_fake_beta2': 0.99,
    'dmd_fake_weight_decay': 1e-4,
}
EXTRA_FIELDS = {'save_dir', 'student_timesteps', 'dmd_target_timesteps',
                'init_from', 'resume_from', 'config_path'}
NON_ALGORITHM = {'save_dir', 'config_path', 'max_steps', 'evaluation',
                 'eval_oss_prefix', 'init_from', 'resume_from', 'prompt_root'}


def student_enabled(config):
    return True


def dmd_enabled(config):
    return config.student_mode == 'awm_dmd_traj'


def adapter_directories(config):
    return {**ADAPTER_DIRS, **({'fake': 'lora_fake_score'} if dmd_enabled(config) else {})}


def config_hash(config):
    algorithm = {k: v for k, v in vars(config).items() if k not in NON_ALGORITHM}
    return hashlib.sha256(json.dumps(algorithm, sort_keys=True).encode()).hexdigest()


def validate_config(config, world_size=None):
    c = vars(config)
    unknown = set(c) - set(DEFAULTS) - EXTRA_FIELDS
    if unknown:
        raise ValueError(f'Unknown NFT settings: {sorted(unknown)}')
    if config.mixed_precision not in ('no', 'bf16'):
        raise ValueError('NFT training supports no/bf16 precision; fp16 is unsupported')
    for key, value in c.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
        if key in DEFAULTS and isinstance(DEFAULTS[key], bool) and type(value) is not bool:
            raise ValueError(f'{key} must be a boolean')
    for key in ('expected_world_size', 'resolution', 'num_prompts_per_epoch',
                'num_samples_per_prompt', 'sampling_batch_size', 'reward_batch_size',
                'eval_batch_size', 'teacher_micro_batch_size', 'loss_batch_size',
                'max_steps', 'save_every', 'eval_every', 'lora_rank', 'lora_alpha'):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config.resolution % 8 or type(config.seed) is not int or config.seed < 0:
        raise ValueError('resolution must be divisible by 8; seed must be a nonnegative integer')
    if type(config.eval_prompt_limit) is not int or config.eval_prompt_limit < 0:
        raise ValueError('eval_prompt_limit must be a nonnegative integer')
    if config.prompts != 'pickscore':
        raise ValueError('The NFT recipes use PickScore prompts/reward')
    world_size = config.expected_world_size if world_size is None else world_size
    if world_size != config.expected_world_size:
        raise ValueError(f'Expected {config.expected_world_size} workers, got {world_size}')
    if config.num_prompts_per_epoch % world_size:
        raise ValueError('num_prompts_per_epoch must be divisible by world size')
    local_samples = config.num_prompts_per_epoch // world_size * config.num_samples_per_prompt
    for key in ('sampling_batch_size', 'teacher_micro_batch_size', 'loss_batch_size'):
        if local_samples % c[key]:
            raise ValueError(f'local_samples={local_samples} must be divisible by {key}={c[key]}')
    fixed = {'teacher_num_steps': 10, 'teacher_train_timesteps': 9,
             'teacher_eval_flow_steps': 40, 'teacher_solver': 'dpm2',
             'teacher_deterministic': True, 'teacher_guidance_scale': 1.0}
    for key, value in fixed.items():
        if c[key] != value:
            raise ValueError(f'{key} must remain {value!r} for NFT')
    if config.save_every != config.eval_every:
        raise ValueError('save_every and eval_every must match')
    expected_steps = {'awm': 8, 'awm_dmd_traj': 4}.get(config.student_mode)
    if expected_steps is None or config.student_num_steps != expected_steps:
        raise ValueError('NFT requires 8-step awm or 4-step awm_dmd_traj')
    if hasattr(config, 'student_timesteps'):
        ts = config.student_timesteps
        if (not isinstance(ts, list) or len(ts) != expected_steps
                or any(not isinstance(t, (int, float)) or not math.isfinite(t) or not 0 < t <= 1000 for t in ts)
                or any(a <= b for a, b in zip(ts, ts[1:]))):
            raise ValueError('student_timesteps must contain descending 4/8 anchors in (0,1000]')
    for key in ('teacher_lr', 'student_lr', 'dmd_fake_lr', 'adam_epsilon',
                'max_grad_norm', 'nft_interpolation_beta', 'teacher_adv_clip',
                'student_adv_clip', 'dmd_scheduler_shift', 'dmd_fake_logit_std'):
        if not isinstance(c[key], (float, int)) or c[key] <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ('teacher_beta1', 'teacher_beta2', 'student_beta1', 'student_beta2',
                'dmd_fake_beta1', 'dmd_fake_beta2', 'student_ema_decay'):
        if not 0 <= c[key] < 1:
            raise ValueError(f'{key} must be in [0,1)')
    for key in ('teacher_weight_decay', 'student_weight_decay', 'dmd_fake_weight_decay',
                'teacher_kl_to_base', 'student_kl_to_old', 'student_kl_to_teacher',
                'student_ema_warmup_rate', 'amd_loss_weight', 'dmd_loss_weight'):
        if c[key] < 0:
            raise ValueError(f'{key} cannot be negative')
    if dmd_enabled(config):
        required = {'dmd_fake_update_ratio': 6, 'dmd_num_inference_steps': 4,
                    'dmd_real_adapter': 'old', 'dmd_real_guidance_scale': 1.0,
                    'dmd_fake_guidance_scale': 1.0, 'dmd_generator_guidance_scale': 1.0,
                    'dmd_fake_timestep_sampling': 'logit_normal',
                    'dmd_generator_timestep_sampling': 'uniform',
                    'dmd_fake_loss_weighting': 'sd3', 'dmd_use_shifted_sigma_table': True}
        for key, value in required.items():
            if c[key] != value:
                raise ValueError(f'{key} must remain {value!r} for NFT DMD')
        if local_samples // config.loss_batch_size != config.dmd_fake_update_ratio:
            raise ValueError('Six Fake updates require six complete local loss batches')
        if config.dmd_loss_batch_size != config.loss_batch_size:
            raise ValueError('dmd_loss_batch_size must equal loss_batch_size')
        if c.get('dmd_target_timesteps') != c.get('student_timesteps') or not c.get('student_timesteps'):
            raise ValueError('DMD and AWM require the same explicit four anchors')
        for prefix in ('dmd', 'dmd_fake'):
            if not 0 <= c[prefix + '_min_step'] < c[prefix + '_max_step'] < 1000:
                raise ValueError(f'{prefix} timestep limits must satisfy 0 <= min < max < 1000')
        if not 0 < config.dmd_teacher_source_timestep <= 1000:
            raise ValueError('DMD source timestep must be in (0,1000]')
    if not c.get('save_dir') or not isinstance(config.evaluation, dict):
        raise ValueError('save_dir is required; evaluation must be a mapping')
    from rest_training.storage import validate_oss_prefix
    validate_oss_prefix(config.eval_oss_prefix)
    return local_samples


def load_config(path, overrides=None):
    import yaml
    path = Path(path)
    if not path.is_file():
        path = next((p for p in (ROOT / path, ROOT / 'configs' / path,
                    ROOT / 'configs' / (str(path) + '.yaml')) if p.is_file()), path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError('NFT config must be a mapping')
    values = {**DEFAULTS, **raw, **(overrides or {}), 'config_path': str(path.resolve())}
    if values.get('init_from') or values.get('resume_from'):
        raise ValueError('Initialization/resume must be explicitly selected on the CLI')
    if overrides and 'save_dir' in overrides and 'eval_oss_prefix' not in overrides:
        values['eval_oss_prefix'] = None
    for key in ('save_dir', 'prompt_root'):
        if key in values:
            p = Path(values[key]).expanduser()
            values[key] = str((p if p.is_absolute() else ROOT / p).resolve())
    config = argparse.Namespace(**values)
    validate_config(config)
    return config


def cli(argv=None):
    parser = argparse.ArgumentParser(description='NFT Teacher + 8-step AWM / 4-step AWM-DMD Student')
    parser.add_argument('config', help='YAML path or name under configs/')
    parser.add_argument('--dry-run', action='store_true', help='Validate configuration without loading models')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--init_from', help='NFT checkpoint weights only; restart counters at zero')
    group.add_argument('--resume_from', '--resume', dest='resume_from', help='Complete REST-NFT checkpoint')
    args, extras = parser.parse_known_args(argv)
    if len(extras) % 2 or any(not extras[i].startswith('--') for i in range(0, len(extras), 2)):
        parser.error('Overrides must be --key value pairs')
    import yaml
    config = load_config(args.config, {extras[i][2:]: yaml.safe_load(extras[i+1]) for i in range(0, len(extras), 2)})
    if args.dry_run:
        print(json.dumps(vars(config), indent=2, ensure_ascii=False))
        return
    from .trainer import main
    main(config, init_from=args.init_from, resume_from=args.resume_from)
