import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = {
    'seed': 42, 'mixed_precision': 'bf16', 'wandb_project': None,
    'adv_clip_max': 1.0, 'adv_shift': 0.5, 'student_reward_multiplier': 1.0,
    'student_kl_beta_old': 0.2, 'student_eval_guidance_scale': 1.0,
    'student_ema_decay': 0.9, 'student_ema_warmup_rate': 0.01,
    'eval_ema_decay': 0.9, 'eval_ema_warmup_rate': None,
    'reward_adv_normalize_by_weight_sum': True, 'reward_adv_weights': {},
    'teacher_holdout_size': 0,
    'max_grad_norm': 1.0, 'prompt_root': 'prompts',
    'dmd_loss_weight': 2.0, 'amd_loss_weight': 1.0,
    'dmd_fake_lr': 3e-5, 'dmd_fake_beta1': 0.9, 'dmd_fake_beta2': 0.99,
    'dmd_fake_weight_decay': 1e-4, 'dmd_fake_update_ratio': 6,
    'dmd_loss_batch_size': 24, 'dmd_use_shifted_sigma_table': True,
    'dmd_scheduler_shift': 3.0, 'dmd_fake_timestep_sampling': 'logit_normal',
    'dmd_fake_logit_mean': 0.0, 'dmd_fake_logit_std': 1.0,
    'dmd_fake_loss_weighting': 'sd3', 'dmd_generator_timestep_sampling': 'uniform',
    'dmd_min_step': 20.0, 'dmd_max_step': 980.0,
    'dmd_fake_min_step': 0.0, 'dmd_fake_max_step': 999.0,
    'dmd_real_adapter': 'old', 'dmd_real_guidance_scale': 2.0,
    'dmd_fake_guidance_scale': 1.0, 'dmd_generator_guidance_scale': 1.0,
    'dmd_gradient_normalization': True, 'evaluation': {},
}
TRAINING_FIELDS = {
    'model_name', 'save_dir', 'prompts', 'rewards', 'validation_rewards', 'reward_multiplier',
    'scale_rewards', 'eval_every_n_epochs', 'resolution', 'num_train_inference_steps',
    'num_eval_inference_steps', 'train_guidance_scale', 'eval_guidance_scale', 'timestep_sampling',
    'student_mode', 'student_num_steps', 'student_timesteps', 'student_lr',
    'lora_rank', 'lora_alpha', 'num_prompts_per_epoch', 'num_samples_per_prompt',
    'num_loss_targets_per_sample', 'num_optim_steps_per_epoch', 'loss_batch_size',
    'sampling_batch_size', 'reward_batch_size', 'lr', 'weight_decay', 'beta1', 'beta2',
    'ema_decay', 'ema_warmup_rate', 'max_train_steps', 'init_from', 'resume_from', 'config_path',
    'teacher_ema_increase_after_step', 'teacher_ema_increased_decay',
    'dmd_target_timesteps', 'dmd_num_inference_steps', 'dmd_random_stop_idx',
    'dmd_generator_scheduler', 'dmd_student_awm_weighting', 'eval_oss_prefix',
}
NON_ALGORITHM_KEYS = {'save_dir', 'max_train_steps', 'evaluation', 'wandb_project',
                      'vis_freq', 'plot_freq', 'eval_oss_prefix', 'config_path', 'resume_from', 'init_from'}


def load_config(path, overrides=None):
    import yaml
    candidate = Path(path)
    if not candidate.is_file():
        candidate = ROOT / 'configs' / (str(path) if str(path).endswith('.yaml') else str(path) + '.yaml')
    if not candidate.is_file():
        raise FileNotFoundError(path)
    with candidate.open() as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError('Training config must be a mapping')
    config = dict(DEFAULTS)
    config.update(raw)
    config.update(overrides or {})
    config['config_path'] = str(candidate.resolve())
    if config.get('resume_from') or config.get('init_from') or 'start_epoch' in config or 'load_adapters' in config:
        raise ValueError('Use explicit --resume or --init_from; config resume/start_epoch is unsupported')
    validate_config(config)
    return argparse.Namespace(**config)


def validate_config(c):
    unknown = set(c) - set(DEFAULTS) - TRAINING_FIELDS
    if unknown:
        raise ValueError(f'Unsupported training settings: {sorted(unknown)}')
    if c.get('student_mode') not in ('awm', 'awm_dmd_traj'):
        raise ValueError('Only awm and awm_dmd_traj are supported')
    for name in ('max_train_steps', 'eval_every_n_epochs', 'num_prompts_per_epoch',
                 'num_samples_per_prompt', 'num_loss_targets_per_sample', 'loss_batch_size',
                 'sampling_batch_size', 'reward_batch_size'):
        if not isinstance(c.get(name), int) or c[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if c.get('num_optim_steps_per_epoch') != 1:
        raise ValueError('Paper trainer uses one Teacher and Student update per training step')
    if c.get('scale_rewards') != 'epoch' or c.get('timestep_sampling') != 'weighted':
        raise ValueError('Paper trainer requires epoch reward normalization and weighted Teacher timesteps')
    if c['adv_clip_max'] <= 0 or c['mixed_precision'] not in ('no', 'bf16'):
        raise ValueError('Training requires positive advantage clip and precision no/bf16; fp16 LoRA gradients cannot be unscaled safely')
    steps = 4 if c['student_mode'] == 'awm_dmd_traj' else 8
    ts = c.get('student_timesteps', [])
    if c.get('student_num_steps') != steps or len(ts) != steps or any(a <= b for a, b in zip(ts, ts[1:])):
        raise ValueError(f'{c["student_mode"]} requires {steps} descending Student anchors')
    if not isinstance(c.get('evaluation', {}), dict):
        raise ValueError('evaluation must be a separate mapping')
    from .storage import validate_oss_prefix
    validate_oss_prefix(c.get('eval_oss_prefix'))
    after_step = c.get('teacher_ema_increase_after_step')
    increased_decay = c.get('teacher_ema_increased_decay')
    if (after_step is None) != (increased_decay is None):
        raise ValueError('Set teacher_ema_increase_after_step and teacher_ema_increased_decay together')
    if after_step is not None:
        if type(after_step) is not int or after_step < 0:
            raise ValueError('teacher_ema_increase_after_step must be a nonnegative integer')
        if (type(increased_decay) not in (int, float) or not math.isfinite(increased_decay)
                or not 0 <= increased_decay < 1):
            raise ValueError('teacher_ema_increased_decay must be a finite number in [0, 1)')
        base_decays = [c.get('ema_decay'), c.get('eval_ema_decay')]
        for decay in base_decays:
            if decay is not None and (type(decay) not in (int, float) or not math.isfinite(decay)
                                      or not 0 <= decay < 1):
                raise ValueError('Teacher base EMA decays must be finite numbers in [0, 1) or null')
        if increased_decay <= max(decay if decay is not None else 0 for decay in base_decays):
            raise ValueError('teacher_ema_increased_decay must exceed both Teacher base EMA decays')
    if not c['reward_adv_normalize_by_weight_sum']:
        raise ValueError('Paper rewards use normalized advantage weights')
    if c['student_mode'] == 'awm_dmd_traj':
        required = {'dmd_fake_update_ratio': 6, 'dmd_fake_timestep_sampling': 'logit_normal',
                    'dmd_generator_timestep_sampling': 'uniform', 'dmd_fake_loss_weighting': 'sd3',
                    'dmd_use_shifted_sigma_table': True, 'dmd_real_adapter': 'old',
                    'dmd_random_stop_idx': True, 'dmd_num_inference_steps': 4}
        for name, value in required.items():
            if c.get(name, value) != value:
                raise ValueError(f'{name} must remain {value!r} for the paper DMD branch')
        if c.get('dmd_target_timesteps') != c['student_timesteps']:
            raise ValueError('DMD and AWM must share requested source anchors')
    if c.get('dmd_student_awm_weighting', False):
        raise ValueError('The paper DMD term has no advantage weighting')
    if c.get('dmd_generator_scheduler', 'euler') != 'euler':
        raise ValueError('The paper DMD source uses one-step Euler x0 prediction')


def algorithm_config(config):
    data = vars(config) if not isinstance(config, dict) else config
    optional_keys = {'teacher_ema_increase_after_step', 'teacher_ema_increased_decay'}
    return {k: v for k, v in data.items() if k not in NON_ALGORITHM_KEYS
            and not (k in optional_keys and v is None)}


def config_hash(config):
    return hashlib.sha256(json.dumps(algorithm_config(config), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cli(argv=None):
    parser = argparse.ArgumentParser(description='Paper REST: joint RAM Teacher + AWM/DMD Student training')
    parser.add_argument('config', help='YAML path or name under configs/')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--resume', '--resume_from', dest='resume', help='Complete REST checkpoint, including all state')
    group.add_argument('--init_from', help='Weights-only initialization from a checkpoint; training starts at zero')
    parser.add_argument('--dry-run', action='store_true', help='Validate config and print it without loading models or running training')
    args, extras = parser.parse_known_args(argv)
    if len(extras) % 2 or any(not extras[i].startswith('--') for i in range(0, len(extras), 2)):
        parser.error('Overrides must be --key value pairs')
    import yaml
    overrides = {extras[i][2:]: yaml.safe_load(extras[i+1]) for i in range(0, len(extras), 2)}
    config = load_config(args.config, overrides)
    if args.dry_run:
        print(json.dumps(vars(config), indent=2, ensure_ascii=False))
        return
    from .trainer import main
    main(config, resume=args.resume, init_from=args.init_from)
