import hashlib
import subprocess
from pathlib import Path

FILENAMES = ("adapter_model.bin", "adapter_model.safetensors")
ADAPTER_DIRECTORIES = {
    "lora", "lora_old", "lora_eval", "lora_student", "lora_student_old", "lora_fake",
}


def resolve_adapter_path(path_like, adapter="lora_student_old"):
    path = Path(path_like)
    if path.is_file() and path.suffix in (".bin", ".safetensors"):
        return path
    if path.is_dir():
        for directory in (path, path / adapter):
            for name in FILENAMES:
                candidate = directory / name
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(f"No adapter weights at {path} or its {adapter}/ directory; refusing to use different weights")


def remote_candidates(uri, adapter):
    uri = uri.rstrip("/")
    name = uri.rsplit("/", 1)[-1]
    if Path(name).suffix in (".bin", ".safetensors"):
        return [uri]
    directory = uri if name in ADAPTER_DIRECTORIES or name == adapter else f"{uri}/{adapter}"
    return [f"{directory}/{name}" for name in FILENAMES]


def download_adapter(uri, adapter, cache_dir):
    identity = hashlib.sha256(uri.encode()).hexdigest()[:20]
    destination = Path(cache_dir) / identity
    destination.mkdir(parents=True, exist_ok=True)
    errors = []
    for candidate in remote_candidates(uri, adapter):
        final = destination / candidate.rsplit("/", 1)[-1]
        temporary = final.with_name(final.name + ".partial")
        result = subprocess.run(["ossutil", "cp", "-f", candidate, str(temporary)],
                                check=False, capture_output=True, text=True)
        if result.returncode == 0 and temporary.is_file() and temporary.stat().st_size:
            temporary.replace(final)
            return final
        temporary.unlink(missing_ok=True)
        errors.append(f"{candidate}: {result.stderr.strip()}")
    raise RuntimeError("Could not download requested adapter: " + "; ".join(errors))


def load_adapter_state(path):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)
