import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from .config import adapter_directories, config_hash

SCHEMA = 'rest-nft-v1'


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(rng):
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if rng['cuda'] is not None:
        if not torch.cuda.is_available() or len(rng['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device/RNG layout changed; exact resume is unavailable')
        torch.cuda.set_rng_state_all(rng['cuda'])


def adapter_state(model, name):
    token = f'.{name}.'
    result = {k.replace(token, '.'): v.detach().cpu().contiguous().clone()
              for k, v in model.state_dict().items() if 'lora_' in k and token in k}
    if not result:
        raise ValueError(f'No LoRA tensors for {name}')
    return result


def load_adapters(path, model, config):
    root = Path(path)
    expected = model.state_dict()
    pending = []
    for name, folder in adapter_directories(config).items():
        files = [root / folder / f'adapter_model.{ext}' for ext in ('safetensors', 'bin')]
        file = next((f for f in files if f.is_file()), None)
        if file is None:
            raise ValueError(f'Missing top-level NFT adapter: {root / folder}')
        state = load_file(str(file), device='cpu') if file.suffix == '.safetensors' else torch.load(file, map_location='cpu', weights_only=True)
        token = f'.{name}.'
        targets = {k.replace(token, '.'): k for k in expected if 'lora_' in k and token in k}
        if set(targets) != set(state):
            raise ValueError(f'Adapter {name} keys differ; missing={set(targets)-set(state)}, extra={set(state)-set(targets)}')
        for key, target in targets.items():
            if state[key].shape != expected[target].shape:
                raise ValueError(f'Adapter {name} shape differs: {key}')
            pending.append((expected[target], state[key]))
    with torch.no_grad():
        for target, value in pending:
            target.copy_(value)


def required_files(config, optimizers):
    return {f'{directory}/adapter_model.safetensors' for directory in adapter_directories(config).values()} | {
        f'{name}_optimizer.pt' for name in optimizers} | {'training_state.pt'}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def save_checkpoint(model, optimizers, config, state, accelerator, fingerprint):
    world = accelerator.num_processes
    rank_rng = capture_rng()
    rng_by_rank = [rank_rng]
    if world > 1:
        if not dist.is_initialized():
            raise RuntimeError('Distributed checkpoint needs an initialized process group')
        rng_by_rank = [None] * world
        dist.all_gather_object(rng_by_rank, rank_rng)
    root = Path(config.save_dir) / 'checkpoints' / f'checkpoint-{state["completed_steps"]}'
    error = None
    if accelerator.is_main_process:
        staging = None
        try:
            if root.exists():
                raise FileExistsError(f'Refusing to overwrite {root}')
            root.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix='.nft-writing-', dir=root.parent))
            for name, directory in adapter_directories(config).items():
                folder = staging / directory
                folder.mkdir()
                save_file(adapter_state(model, name), str(folder / 'adapter_model.safetensors'))
                model.peft_config[name].save_pretrained(str(folder))
            for name, optimizer in optimizers.items():
                torch.save(optimizer.state_dict(), staging / f'{name}_optimizer.pt')
            torch.save({'schema': SCHEMA, 'world_size': world, 'state': dict(state),
                        'config_hash': config_hash(config), 'fingerprint': fingerprint,
                        'optimizer_names': sorted(optimizers), 'rng_by_rank': rng_by_rank,
                        'adapter_directories': adapter_directories(config)}, staging / 'training_state.pt')
            manifest = {str(p.relative_to(staging)): sha256(p) for p in staging.rglob('*') if p.is_file()}
            (staging / 'complete.json').write_text(json.dumps(manifest, indent=2) + '\n')
            os.rename(staging, root)
            staging = None
            latest = Path(config.save_dir) / '.latest-writing'
            latest.write_text(str(root.resolve()) + '\n')
            os.replace(latest, Path(config.save_dir) / 'latest.txt')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            if staging is not None:
                shutil.rmtree(staging)
    if world > 1:
        message = [error]
        dist.broadcast_object_list(message, src=0)
        error = message[0]
    if error:
        raise RuntimeError(f'NFT checkpoint was not published: {error}')
    accelerator.wait_for_everyone()
    return root


def load_checkpoint(path, model, optimizers, config, accelerator, fingerprint):
    root = Path(path).resolve()
    if not (root / 'complete.json').is_file():
        raise ValueError('Legacy/incomplete checkpoint: use --init_from for weights-only initialization')
    manifest = json.loads((root / 'complete.json').read_text())
    if not required_files(config, optimizers) <= set(manifest):
        raise ValueError('Checkpoint manifest is missing required adapter/optimizer/state files')
    for name, digest in manifest.items():
        file = (root / name).resolve()
        if root not in file.parents or not file.is_file() or sha256(file) != digest:
            raise ValueError(f'Checkpoint integrity failure: {name}')
    # Load trusted checkpoints only.
    saved = torch.load(root / 'training_state.pt', map_location='cpu', weights_only=False)
    if saved.get('schema') != SCHEMA or saved.get('world_size') != accelerator.num_processes:
        raise ValueError('NFT checkpoint schema/world size differs')
    if saved.get('config_hash') != config_hash(config) or saved.get('fingerprint') != fingerprint:
        raise ValueError('NFT training configuration, prompt data or schedule changed')
    if saved.get('optimizer_names') != sorted(optimizers) or saved.get('adapter_directories') != adapter_directories(config):
        raise ValueError('Checkpoint optimizer/adapter set differs')
    if len(saved.get('rng_by_rank', [])) != accelerator.num_processes:
        raise ValueError('Checkpoint rank RNG set is incomplete')
    state = saved['state']
    if state['completed_steps'] > config.max_steps:
        raise ValueError('max_steps is below the checkpoint training step')
    if state['last_validation_step'] != state['completed_steps']:
        raise ValueError('Checkpoint was not saved at a completed validation boundary')
    load_adapters(root, model, config)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(torch.load(root / f'{name}_optimizer.pt', map_location='cpu', weights_only=True))
    return state, saved['rng_by_rank'][accelerator.process_index]
