from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIGMAS = {
    8: [1.0, 0.9623857, 0.8940031, 0.8378547, 0.7309743,
        0.6382401, 0.5200742, 0.2663297, 0.0],
    4: [1.0, 0.8940030336, 0.7309743166, 0.5200741291, 0.0],
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expand_path(value):
    value = os.path.expanduser(os.path.expandvars(str(value)))
    if re.search(r"\$\{?\w+", value):
        raise ValueError(f"Unset environment variable in path: {value}")
    return value


def local_path(value, root=ROOT):
    path = Path(expand_path(value))
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def load_config(config_path, *, checkpoint=None, model=None, output_dir=None,
                base_model=False, allow_missing_checkpoint=False, resolved_schedule=None, root=ROOT):
    import yaml

    config_path = Path(config_path)
    if not config_path.is_file():
        config_path = local_path(config_path, root)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("evaluation"), dict):
        raise ValueError("Training config must contain an evaluation mapping")
    supplied = raw["evaluation"]
    known = {"model", "checkpoint", "adapter", "num_steps", "cfg_scale",
             "start_cfg", "end_cfg", "resolution", "mixed_precision", "seed",
             "batch_size", "sigmas", "lora_rank", "lora_alpha", "prompt_sets",
             "output_dir", "sampler", "resolved_schedule", "model_timesteps"}
    unknown = set(supplied) - known
    if unknown:
        raise ValueError(f"Unknown evaluation settings: {sorted(unknown)}")
    cfg = dict(model=raw.get("model_name"), checkpoint=None,
               adapter="lora_student_old", num_steps=8, cfg_scale=1.0,
               start_cfg=0, end_cfg=100, resolution=512, mixed_precision="bf16",
               seed=42, batch_size=8, lora_rank=32, lora_alpha=64, sampler="ram")
    cfg.update(supplied)
    if model is not None:
        cfg["model"] = model
    if checkpoint is not None:
        cfg["checkpoint"] = checkpoint
    if output_dir is not None:
        cfg["output_dir"] = output_dir
    if resolved_schedule is not None:
        cfg["resolved_schedule"] = resolved_schedule
    cfg["base_model"] = bool(base_model)
    if base_model:
        if checkpoint is not None:
            raise ValueError("--base-model and --checkpoint are mutually exclusive")
        cfg["checkpoint"] = None
    elif not cfg.get("checkpoint") and not allow_missing_checkpoint:
        raise ValueError("Supply --checkpoint (or evaluation.checkpoint); use --base-model explicitly for base weights")
    if not cfg.get("model") or not cfg.get("output_dir"):
        raise ValueError("evaluation.model and evaluation.output_dir are required")
    for key in ("num_steps", "resolution", "batch_size", "lora_rank", "lora_alpha"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"evaluation.{key} must be a positive integer")
    for key in ("seed", "start_cfg", "end_cfg"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f"evaluation.{key} must be a nonnegative integer")
    if cfg["resolution"] % 8:
        raise ValueError("evaluation.resolution must be divisible by 8")
    if cfg["end_cfg"] < cfg["start_cfg"]:
        raise ValueError("end_cfg must be greater than or equal to start_cfg")
    if cfg["mixed_precision"] not in {"no", "fp16", "bf16"}:
        raise ValueError("mixed_precision must be no, fp16 or bf16")
    if not isinstance(cfg["cfg_scale"], (int, float)) or not math.isfinite(cfg["cfg_scale"]) or cfg["cfg_scale"] < 0:
        raise ValueError("cfg_scale must be finite and nonnegative")
    if cfg['sampler'] not in ('ram', 'nft'):
        raise ValueError('sampler must be ram or nft')
    if cfg['sampler'] == 'ram':
        if cfg.get('resolved_schedule'):
            raise ValueError('resolved_schedule requires sampler=nft')
        if 'model_timesteps' in supplied:
            raise ValueError('model_timesteps requires sampler=nft')
        cfg["sigmas"] = cfg.get("sigmas", SIGMAS.get(cfg["num_steps"]))
        if not isinstance(cfg["sigmas"], list) or len(cfg["sigmas"]) != cfg["num_steps"] + 1:
            raise ValueError("sigmas must contain num_steps + 1 entries")
        cfg["sigmas"] = [float(s) for s in cfg["sigmas"]]
        if (not all(math.isfinite(s) and 0 <= s <= 1 for s in cfg["sigmas"])
                or cfg["sigmas"][0] != 1.0 or cfg["sigmas"][-1] != 0.0
                or not all(a > b for a, b in zip(cfg["sigmas"], cfg["sigmas"][1:]))):
            raise ValueError("sigmas must strictly decrease from 1.0 to 0.0")
    elif cfg['num_steps'] not in (4, 8) or cfg['cfg_scale'] != 1.0:
        raise ValueError('NFT requires 4/8 steps and CFG=1')
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["adapter"]):
        raise ValueError("adapter must be a single adapter directory name")
    cfg["model"] = expand_path(cfg["model"])
    if (Path(cfg["model"]).is_absolute() or cfg["model"].startswith(".")
            or (Path(root) / cfg["model"]).exists()):
        cfg["model"] = str(local_path(cfg["model"], root))
    cfg["output_dir"] = str(local_path(cfg["output_dir"], root))
    if cfg["checkpoint"]:
        cfg["checkpoint"] = expand_path(cfg["checkpoint"])
        if not cfg["checkpoint"].startswith("oss://"):
            cfg["checkpoint"] = str(local_path(cfg["checkpoint"], root))
    if cfg['sampler'] == 'nft':
        from .nft import load_schedule, schedule_from_sigmas
        inline = None
        if 'sigmas' in supplied:
            inline = schedule_from_sigmas(cfg['sigmas'], cfg.get('model_timesteps'), cfg['num_steps'])
        elif 'model_timesteps' in supplied:
            raise ValueError('NFT model_timesteps requires sigmas')
        schedule_path = cfg.get('resolved_schedule')
        if schedule_path:
            schedule_path = local_path(schedule_path, root)
        elif inline is None and cfg['checkpoint'] and not cfg['checkpoint'].startswith('oss://'):
            candidate = Path(cfg['checkpoint'])
            if candidate.is_file():
                candidate = candidate.parent
            for folder in [candidate, *list(candidate.parents)[:3]]:
                if (folder / 'resolved_timestep_schedule.json').is_file():
                    schedule_path = folder / 'resolved_timestep_schedule.json'
                    break
        cfg['resolved_schedule'] = str(schedule_path) if schedule_path else None
        cfg['requires_schedule'] = schedule_path is None and inline is None
        if schedule_path:
            cfg['nft_schedule'] = load_schedule(schedule_path, cfg['num_steps'])
            cfg['resolved_schedule_sha256'] = sha256_file(schedule_path)
        elif inline is not None:
            cfg['nft_schedule'] = inline
        elif not allow_missing_checkpoint:
            raise ValueError('NFT requires config sigmas, --resolved-schedule or resolved_timestep_schedule.json beside the checkpoint')
        if 'nft_schedule' in cfg:
            cfg['sigmas'] = cfg['nft_schedule']['start_sigmas'] + [cfg['nft_schedule']['end_sigmas'][-1]]
            cfg['model_timesteps'] = cfg['nft_schedule']['student_model_timesteps']
    sets = cfg.get("prompt_sets")
    if not isinstance(sets, list) or not sets:
        raise ValueError("evaluation.prompt_sets must be a nonempty ordered list")
    names = set()
    for item in sets:
        if not isinstance(item, dict) or set(item) != {"name", "path"}:
            raise ValueError("Each prompt_sets item must contain name and path")
        name = item["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError("Prompt set names must be unique safe filename components")
        names.add(name)
        item["path"] = str(local_path(item["path"], root))
    cfg["config_path"] = str(config_path.resolve())
    cfg["config_sha256"] = sha256_file(config_path)
    return cfg


def build_entries(prompt_sets):
    entries, sources = [], []
    for item in prompt_sets:
        path = Path(item["path"])
        prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not prompts:
            raise ValueError(f"Prompt file is empty: {path}")
        sources.append(dict(name=item["name"], path=str(path), count=len(prompts), sha256=sha256_file(path)))
        for index, prompt in enumerate(prompts):
            entries.append(dict(prompt_set=item["name"], prompt_index=index, prompt=prompt))
    return entries, sources


def iter_batches(entries, batch_size, seed):
    for start in range(0, len(entries), batch_size):
        yield start, seed + start, entries[start:start + batch_size]
