import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
from .config import algorithm_config, config_hash

SCHEMA_VERSION = 1
ADAPTER_DIRS = {'default': 'lora', 'old': 'lora_old', 'evaluation': 'lora_eval',
                'student': 'lora_student', 'student_old': 'lora_student_old', 'fake': 'lora_fake'}


def capture_rng(prompt_rng):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'prompt': prompt_rng.getstate()}


def restore_rng(state, prompt_rng):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device layout changed; exact resume is unavailable')
        torch.cuda.set_rng_state_all(state['cuda'])
    prompt_rng.setstate(state['prompt'])


def adapter_state(model, name):
    token = f'.{name}.'
    result = {key.replace(token, '.'): value.detach().cpu().clone()
              for key, value in model.state_dict().items() if 'lora_' in key and token in key}
    if not result:
        raise ValueError(f'No LoRA tensors for adapter {name}')
    return result


def _load_tensor_file(path):
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    return torch.load(path, map_location='cpu', weights_only=True)


def load_adapters(path, model, require_fake=True):
    path = Path(path)
    expected = model.state_dict()
    pending = []
    for name, directory in ADAPTER_DIRS.items():
        folder = path / directory
        file = folder / 'adapter_model.bin'
        if not file.is_file():
            file = folder / 'adapter_model.safetensors'
        if not file.is_file() and name == 'fake' and not require_fake:
            continue
        if not file.is_file():
            raise ValueError(f'Missing adapter weights: {folder}')
        supplied = _load_tensor_file(file)
        token = f'.{name}.'
        targets = {key.replace(token, '.'): key for key in expected if 'lora_' in key and token in key}
        if set(supplied) != set(targets):
            raise ValueError(f'{directory}: adapter keys differ (missing={set(targets)-set(supplied)}, extra={set(supplied)-set(targets)})')
        for key, target in targets.items():
            if supplied[key].shape != expected[target].shape:
                raise ValueError(f'{directory}: incompatible tensor shape for {key}')
            pending.append((expected[target], supplied[key]))
    # Validate before mutation.
    with torch.no_grad():
        for target, value in pending:
            target.copy_(value)


def _distributed():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() else None


def save_checkpoint(save_dir, model, optimizers, config, state, prompt_rng, accelerator, data_fingerprint):
    rank_rng = capture_rng(prompt_rng)
    world = accelerator.num_processes
    dist = _distributed()
    if world > 1:
        if dist is None:
            raise RuntimeError('Distributed checkpoint requires an initialized process group')
        rng_states = [None] * world
        dist.all_gather_object(rng_states, rank_rng)
    else:
        rng_states = [rank_rng]
    destination = Path(save_dir) / 'checkpoints' / f'checkpoint-{state["completed_steps"]}'
    error = None
    if accelerator.is_main_process:
        staging = None
        try:
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite checkpoint: {destination}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix='.checkpoint-writing-', dir=destination.parent))
            for name, directory in ADAPTER_DIRS.items():
                folder = staging / directory
                folder.mkdir()
                torch.save(adapter_state(model, name), folder / 'adapter_model.bin')
            for name, optimizer in optimizers.items():
                torch.save(optimizer.state_dict(), staging / f'{name}_optimizer.pt')
            payload = {'schema_version': SCHEMA_VERSION, 'world_size': world,
                       'config_hash': config_hash(config), 'algorithm_config': algorithm_config(config),
                       'data_fingerprint': data_fingerprint, 'state': dict(state), 'rng_by_rank': rng_states,
                       'optimizer_names': sorted(optimizers),
                       'scaler': accelerator.scaler.state_dict() if accelerator.scaler is not None else None}
            torch.save(payload, staging / 'training_state.pt')
            torch.save({'epoch': state['completed_steps'], **state}, staging / 'epoch_state.pt')
            # Publish the manifest last.
            manifest = {str(file.relative_to(staging)): hashlib.sha256(file.read_bytes()).hexdigest()
                        for file in staging.rglob('*') if file.is_file()}
            (staging / 'complete.json').write_text(json.dumps(manifest, indent=2))
            os.rename(staging, destination)
            staging = None
            latest_tmp = Path(save_dir) / '.latest-writing'
            latest_tmp.write_text(str(destination.resolve()))
            os.replace(latest_tmp, Path(save_dir) / 'latest.txt')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            if staging is not None:
                shutil.rmtree(staging)
    if dist is not None:
        message = [error]
        dist.broadcast_object_list(message, src=0)
        error = message[0]
    if error:
        raise RuntimeError(f'Checkpoint was not published: {error}')
    accelerator.wait_for_everyone()
    return destination


def load_checkpoint(path, model, optimizers, config, accelerator, data_fingerprint):
    path = Path(path)
    if not (path / 'complete.json').is_file() or not (path / 'training_state.pt').is_file():
        raise ValueError('Incomplete/legacy checkpoint cannot resume; use --init_from for weights only')
    manifest = json.loads((path / 'complete.json').read_text())
    for relative, expected_hash in manifest.items():
        file = path / relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Checkpoint integrity failure: {relative}')
    # Load trusted checkpoints only.
    saved = torch.load(path / 'training_state.pt', map_location='cpu', weights_only=False)
    if saved['schema_version'] != SCHEMA_VERSION or saved['world_size'] != accelerator.num_processes:
        raise ValueError('Checkpoint schema/world size differs; use --init_from for a new run')
    if saved['config_hash'] != config_hash(config) or saved['data_fingerprint'] != data_fingerprint:
        raise ValueError('Training configuration or prompt data changed; full resume would be incompatible')
    if saved['optimizer_names'] != sorted(optimizers) or len(saved['rng_by_rank']) != accelerator.num_processes:
        raise ValueError('Checkpoint optimizer/RNG set is incomplete')
    state = saved['state']
    if config.max_train_steps < state['completed_steps']:
        raise ValueError('max_train_steps is below the number of completed updates')
    if (saved['scaler'] is None) != (accelerator.scaler is None):
        raise ValueError('Mixed precision scaler does not match checkpoint')
    load_adapters(path, model)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(torch.load(path / f'{name}_optimizer.pt', map_location='cpu', weights_only=True))
    if accelerator.scaler is not None:
        accelerator.scaler.load_state_dict(saved['scaler'])
    return state, saved['rng_by_rank'][accelerator.process_index]
