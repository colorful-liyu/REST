from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

from .checkpoint import download_adapter, load_adapter_state, resolve_adapter_path
from .config import build_entries, iter_batches, load_config, sha256_file

LOG = logging.getLogger(__name__)
LORA_TARGET_MODULES = [
    "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
    "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v",
]


def parser():
    result = argparse.ArgumentParser(description="Generate PNGs using the formal SD3.5 evaluation sampler; no scoring.")
    result.add_argument("--config", required=True, help="Training YAML containing evaluation settings")
    selection = result.add_mutually_exclusive_group()
    selection.add_argument("--checkpoint", help="Checkpoint root, adapter directory, weight file, or oss:// input")
    selection.add_argument("--base-model", action="store_true", help="Explicitly generate with the base model, without an adapter")
    result.add_argument("--model", help="Override base model local path or Hugging Face repository ID")
    result.add_argument("--output-dir", help="Override output directory (must not contain previous generation results)")
    result.add_argument("--resolved-schedule", help="NFT training schedule JSON")
    result.add_argument("--dry-run", action="store_true", help="Validate configuration and local inputs without model imports, downloads, or file writes")
    return result


def load_pipeline(cfg, adapter_path, device, dtype):
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(cfg["model"])
    pipe.set_progress_bar_config(disable=True)
    if cfg.get('sampler') == 'nft':
        from .nft import verify_schedule
        verify_schedule(pipe, cfg['nft_schedule'])
    for module in [pipe.vae, pipe.text_encoder, pipe.text_encoder_2,
                   pipe.text_encoder_3, pipe.transformer]:
        module.requires_grad_(False)
    if adapter_path is not None:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        adapter_cfg = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                                init_lora_weights="gaussian", target_modules=LORA_TARGET_MODULES)
        pipe.transformer = get_peft_model(pipe.transformer, adapter_cfg)
        state = load_adapter_state(adapter_path)
        result = set_peft_model_state_dict(pipe.transformer, state)
        missing_lora = [key for key in result.missing_keys if "lora_" in key]
        if result.unexpected_keys or missing_lora:
            raise ValueError(f"Adapter incompatible with model: missing LoRA keys={missing_lora}, unexpected={result.unexpected_keys}")
    if cfg.get('sampler') == 'nft':
        import torch
        pipe.vae.to(device, dtype=torch.float32)
        for encoder in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
            encoder.to(device, dtype=dtype)
        pipe.transformer.to(device)
        for name, parameter in pipe.transformer.named_parameters():
            if 'lora_' not in name:
                parameter.data = parameter.data.to(dtype)
    else:
        for module in [pipe.transformer, pipe.vae, pipe.text_encoder,
                       pipe.text_encoder_2, pipe.text_encoder_3]:
            module.to(dtype)
        pipe.to(device)
    pipe.transformer.eval()
    return pipe


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def generate_batches(pipe, cfg, entries, image_dir, manifest_handle, device, dtype):
    import torch
    from .sampler import decode_latents, generate_with_partial_cfg, image_filename, tensor_to_pil
    nft = cfg.get('sampler') == 'nft'
    if nft:
        from .nft import generate_images, tensor_to_pil

    writer = csv.DictWriter(manifest_handle, fieldnames=[
        "global_index", "prompt_set", "prompt_index", "prompt", "image_path", "batch_start", "batch_seed",
    ])
    writer.writeheader()
    with torch.no_grad():
        if not nft:
            neg_embeds, _, neg_pooled, _ = pipe.encode_prompt(
                [""], prompt_2=None, prompt_3=None, do_classifier_free_guidance=False)
            sigmas = torch.tensor(cfg["sigmas"], dtype=torch.float32)
        count = 0
        for start, batch_seed, batch in iter_batches(entries, cfg["batch_size"], cfg["seed"]):
            gen = torch.Generator(device=device).manual_seed(batch_seed)
            embeds, _, pooled, _ = pipe.encode_prompt(
                [entry["prompt"] for entry in batch], prompt_2=None, prompt_3=None,
                do_classifier_free_guidance=False)
            if nft:
                images = generate_images(pipe, embeds, pooled, cfg, gen)
            else:
                latents = generate_with_partial_cfg(
                    pipe, embeds, neg_embeds, pooled, neg_pooled,
                    num_steps=cfg["num_steps"], cfg_scale=cfg["cfg_scale"],
                    resolution=cfg["resolution"], start_cfg=cfg["start_cfg"], end_cfg=cfg["end_cfg"],
                    sigmas=sigmas, generator=gen, device=device, dtype=dtype)
                images = decode_latents(pipe, latents)
            for index, entry in enumerate(batch):
                global_index = start + index
                image = tensor_to_pil(images[index])
                name = image_filename(image, entry["prompt_set"], global_index)
                image.save(Path(image_dir) / name)
                writer.writerow(dict(global_index=global_index, **entry,
                                     image_path=f"images/{name}", batch_start=start, batch_seed=batch_seed))
                count += 1
            manifest_handle.flush()
            LOG.info("Generated %d/%d images", count, len(entries))
    return count


def run(cfg, entries, sources, adapter_path):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.get('sampler') == 'nft':
        torch.backends.cuda.matmul.allow_tf32 = True
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[cfg["mixed_precision"]]
    output_dir = Path(cfg["output_dir"])
    image_dir = output_dir / "images"
    if any((output_dir / item).exists() for item in ("generation_config.json", "manifest.csv")) or (image_dir.exists() and any(image_dir.iterdir())):
        raise FileExistsError(f"Generation results already exist at {output_dir}; choose a fresh --output-dir")
    image_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / "generation_config.json"
    versions = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "peft", "numpy", "Pillow")}
    record = dict(cfg, status="running", started_at=datetime.now(timezone.utc).isoformat(),
                  prompt_sources=sources, prompt_count=len(entries), device=str(device),
                  environment=dict(python=platform.python_version(), packages=versions,
                                   cuda=torch.version.cuda))
    write_json(record_path, record)
    try:
        if cfg["checkpoint"] and cfg["checkpoint"].startswith("oss://"):
            adapter_path = download_adapter(cfg["checkpoint"], cfg["adapter"], output_dir / "_oss_cache")
        record["resolved_adapter"] = str(adapter_path) if adapter_path else None
        record["adapter_sha256"] = sha256_file(adapter_path) if adapter_path else None
        write_json(record_path, record)
        pipe = load_pipeline(cfg, adapter_path, device, dtype)
        with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            record["images_written"] = generate_batches(pipe, cfg, entries, image_dir, handle, device, dtype)
        record["status"] = "complete"
        record["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_json(record_path, record)
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        write_json(record_path, record)
        raise
    LOG.info("Saved %d images and manifest to %s", record["images_written"], output_dir)


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config, checkpoint=args.checkpoint, model=args.model,
                      output_dir=args.output_dir, base_model=args.base_model,
                      allow_missing_checkpoint=args.dry_run, resolved_schedule=args.resolved_schedule)
    entries, sources = build_entries(cfg["prompt_sets"])
    adapter_path = None
    if cfg["checkpoint"] and not cfg["checkpoint"].startswith("oss://"):
        adapter_path = resolve_adapter_path(cfg["checkpoint"], cfg["adapter"])
    if args.dry_run:
        print(json.dumps(dict(cfg, prompt_sources=sources, prompt_count=len(entries),
                              resolved_adapter=str(adapter_path) if adapter_path else None,
                              requires_checkpoint=not cfg["base_model"] and not bool(cfg["checkpoint"]),
                              remote_input_unverified=bool(cfg["checkpoint"] and cfg["checkpoint"].startswith("oss://"))),
                         indent=2, ensure_ascii=False))
        return
    run(cfg, entries, sources, adapter_path)
