"""Score images."""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.metadata
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from rest_generation.config import sha256_file

METRICS = ("pickscore", "hpsv2", "aesthetic", "imagereward", "clipscore", "deqa", "ocr", "geneval")
LOG = logging.getLogger(__name__)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input", required=True, help="Generation directory or manifest.csv")
    result.add_argument("--metrics", nargs="+", choices=METRICS, default=["pickscore"])
    result.add_argument("--prompt-set", nargs="+", help="Score only these manifest prompt_set values")
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    result.add_argument("--output-dir", help="New result directory; defaults to metrics_<names> beside the manifest")
    result.add_argument("--deqa-url", help="Trusted DeQA service URL; required when selecting deqa")
    result.add_argument("--dry-run", action="store_true", help="Check manifest and paths without loading reward models")
    return result


def load_entries(input_path, prompt_sets=None):
    manifest = Path(input_path).expanduser().resolve()
    if manifest.is_dir():
        manifest /= "manifest.csv"
    generation_file = manifest.parent / "generation_config.json"
    generation = json.loads(generation_file.read_text()) if generation_file.is_file() else None
    if generation is not None and generation.get("status") != "complete":
        raise ValueError("Image generation is not complete")
    entries, seen, available = [], set(), set()
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"prompt", "image_path"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires prompt and image_path columns")
        for index, row in enumerate(reader):
            group = row.get("prompt_set") or "custom"
            available.add(group)
            if prompt_sets and group not in prompt_sets:
                continue
            path = Path(row["image_path"]).expanduser()
            if not path.is_absolute():
                path = manifest.parent / path
            path = path.resolve()
            if not path.is_file() or not row["prompt"].strip():
                raise ValueError(f"Missing image or prompt at manifest row {index + 2}")
            if path in seen:
                raise ValueError(f"Duplicate image in manifest: {path}")
            seen.add(path)
            entries.append({"global_index": row.get("global_index", str(index)),
                            "prompt_set": group, "prompt": row["prompt"], "image_path": str(path)})
    unknown = set(prompt_sets or []) - available
    if unknown or not entries:
        raise ValueError(f"No matching images or unknown prompt sets: {sorted(unknown)}")
    return manifest, entries, generation


def statistics(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max()),
            "median": float(np.median(values)), "num_samples": int(values.size)}


def write_summary(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate(manifest, entries, generation, args):
    import numpy as np
    import torch
    from PIL import Image
    from .scorers import build_scorer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else manifest.parent / (
        "metrics_" + "_".join(args.metrics))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Results already exist at {output}; choose a fresh --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "transformers", "numpy", "Pillow", "image-reward", "hpsv2", "hpsv2x"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    record = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
              "manifest": str(manifest), "manifest_sha256": sha256_file(manifest),
              "image_count": len(entries), "device": str(device), "batch_size": args.batch_size,
              "generation": generation, "packages": versions, "metrics": {}, "by_prompt_set": {}, "scorers": {},
              "source_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in ("cli.py", "scorers.py")}}
    summary_path = output / "summary.json"
    write_summary(summary_path, record)
    results = [dict(entry, image_sha256=sha256_file(entry["image_path"])) for entry in entries]
    try:
        for name in args.metrics:
            scorer, details = build_scorer(name, device, args.deqa_url)
            values = []
            try:
                for start in range(0, len(entries), args.batch_size):
                    batch = entries[start:start + args.batch_size]
                    images = []
                    for entry in batch:
                        with Image.open(entry["image_path"]) as image:
                            images.append(image.convert("RGB"))
                    with torch.no_grad():
                        scores = scorer(images, [entry["prompt"] for entry in batch])
                    if isinstance(scores, torch.Tensor):
                        scores = scores.detach().cpu().numpy()
                    scores = np.asarray(scores, dtype=np.float64)
                    if scores.shape != (len(batch),) or not np.isfinite(scores).all():
                        raise ValueError(f"{name}: expected one finite score per image, got {scores.shape}")
                    values.extend(scores.tolist())
                    LOG.info("%s: %d/%d", name, len(values), len(entries))
            finally:
                del scorer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            for result, value in zip(results, values, strict=True):
                result[name] = value
            record["metrics"][name] = statistics(values)
            record["scorers"][name] = details
            for group in sorted({entry["prompt_set"] for entry in entries}):
                group_values = [value for entry, value in zip(entries, values, strict=True) if entry["prompt_set"] == group]
                record["by_prompt_set"].setdefault(group, {})[name] = statistics(group_values)
            write_summary(summary_path, record)
        with (output / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        record.update(status="complete", completed_at=datetime.now(timezone.utc).isoformat(),
                      scores_sha256=sha256_file(output / "scores.csv"))
        write_summary(summary_path, record)
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_summary(summary_path, record)
        raise
    print(json.dumps({name: stats["mean"] for name, stats in record["metrics"].items()}, indent=2))
    LOG.info("Saved scores and summary to %s", output)
    return record


def main(argv=None):
    args = parser().parse_args(argv)
    if args.batch_size <= 0 or len(set(args.metrics)) != len(args.metrics):
        raise ValueError("batch-size must be positive and metrics must be unique")
    if "deqa" in args.metrics and not args.deqa_url:
        raise ValueError("Selecting deqa requires --deqa-url")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest, entries, generation = load_entries(args.input, args.prompt_set)
    if args.dry_run:
        counts = {group: sum(entry["prompt_set"] == group for entry in entries)
                  for group in sorted({entry["prompt_set"] for entry in entries})}
        print(json.dumps({"manifest": str(manifest), "image_count": len(entries),
                          "prompt_sets": counts, "metrics": args.metrics}, indent=2))
        return
    return evaluate(manifest, entries, generation, args)
