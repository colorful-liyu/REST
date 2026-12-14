from __future__ import annotations

import os
from pathlib import Path

from rest_generation.config import sha256_file


def setting(name, default):
    return os.path.expandvars(os.path.expanduser(os.environ.get(name, str(default))))


def pixels(images, device):
    import numpy as np
    import torch
    return torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1) for image in images]).to(
        device=device, dtype=torch.float32) / 255.0


def features(value):
    for attribute in ("pooler_output", "image_embeds"):
        if hasattr(value, attribute):
            return getattr(value, attribute)
    return value


def build_scorer(name, device, deqa_url=None):
    if name in {"pickscore", "ocr", "geneval"}:
        import reward_models
        reward = getattr(reward_models, {"pickscore": "PickScore", "ocr": "OCR", "geneval": "Geneval"}[name])().to(device).eval()
        multiplier = 26.0 if name == "pickscore" else 1.0
        def score(images, prompts):
            return reward(pixels(images, device), prompts) * multiplier
        info = {"scale": "raw logit" if name == "pickscore" else "training reward [0,1]"}
        if name == "pickscore":
            from reward_models.reward_ckpt_path import get_pickscore_paths
            info["processor"], info["model"] = get_pickscore_paths()
        return score, info
    if name == "deqa":
        import io
        import pickle
        import requests
        def score(images, prompts):
            encoded = []
            for image in images:
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG")
                encoded.append(buffer.getvalue())
            response = requests.post(deqa_url, data=pickle.dumps({"images": encoded}), timeout=120)
            response.raise_for_status()
            return pickle.loads(response.content)["outputs"]
        return score, {"url": deqa_url, "scale": "service quality score", "encoding": "JPEG / pickle"}
    if name == "imagereward":
        # Bridge Transformers BLIP utilities.
        import transformers.modeling_utils as modeling
        import transformers.pytorch_utils as utilities
        for symbol in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
            if not hasattr(modeling, symbol):
                setattr(modeling, symbol, getattr(utilities, symbol))
        import ImageReward as RM
        model_name = setting("REST_IMAGEREWARD_MODEL", "ImageReward-v1.0")
        model = RM.load(model_name, device=device).eval()
        return lambda images, prompts: [float(model.score(prompt, image)) for image, prompt in zip(images, prompts, strict=True)], {
            "model": model_name, "scale": "ImageReward-v1.0 reward"}
    if name == "hpsv2":
        return build_hps_scorer(device)
    if name in {"aesthetic", "clipscore"}:
        return build_clip_scorer(name, device)
    raise ValueError(f"Unsupported metric: {name}")


def build_clip_scorer(name, device):
    import torch
    from torch import nn
    from transformers import CLIPModel, CLIPProcessor
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize

    model_name = setting("REST_EVAL_CLIP_MODEL", "openai/clip-vit-large-patch14")
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    info = {"model": model_name}
    if name == "aesthetic":
        # Aesthetic predictor: Christoph Schuhmann et al.
        mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                            nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
        checkpoint = setting("REST_AESTHETIC_MLP", Path(__file__).parent / "assets/sac+logos+ava1-l14-linearMSE.pth")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        mlp.load_state_dict({key.removeprefix("layers."): value for key, value in state.items()})
        mlp = mlp.to(device).eval()
        def score(images, prompts):
            inputs = processor(images=images, return_tensors="pt").to(device)
            embeds = features(model.get_image_features(**inputs))
            embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)
            return mlp(embeds).squeeze(1)
        info.update(scale="aesthetic MLP output", mlp=checkpoint, mlp_sha256=sha256_file(checkpoint))
        return score, info
    image_processor = processor.image_processor
    size = image_processor.size
    resize_size = size["shortest_edge"] if "shortest_edge" in size else (size["height"], size["width"])
    crop = image_processor.crop_size
    transform = Compose([Resize(resize_size) if image_processor.do_resize else nn.Identity(),
                         CenterCrop((crop["height"], crop["width"])) if image_processor.do_center_crop else nn.Identity(),
                         Normalize(image_processor.image_mean, image_processor.image_std) if image_processor.do_normalize else nn.Identity()])
    def score(images, prompts):
        text = processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        return model(pixel_values=transform(pixels(images, device)), **text).logits_per_image.diagonal() / 30.0
    info["scale"] = "CLIP matching logit / 30"
    return score, info


def build_hps_scorer(device):
    import torch
    from hpsv2.src.open_clip import create_model, get_tokenizer
    from huggingface_hub import hf_hub_download
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as transforms

    base = setting("REST_HPS_CLIP_WEIGHT", "laion2B-s32B-b79K")
    checkpoint = os.environ.get("REST_HPS_CHECKPOINT")
    checkpoint = setting("REST_HPS_CHECKPOINT", "") if checkpoint else hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt")
    model = create_model("ViT-H-14", base, precision="fp32", device=device, output_dict=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    model.eval()
    tokenizer = get_tokenizer("ViT-H-14")
    size = model.visual.image_size
    size = size[0] if isinstance(size, tuple) else size
    mean = getattr(model.visual, "image_mean", (0.48145466, 0.4578275, 0.40821073))
    std = getattr(model.visual, "image_std", (0.26862954, 0.26130258, 0.27577711))
    def score(images, prompts):
        tensor = pixels(images, device)
        height, width = tensor.shape[-2:]
        scale = size / float(max(height, width))
        if scale != 1.0:
            new_height, new_width = round(height * scale), round(width * scale)
            tensor = transforms.resize(tensor, (new_height, new_width), InterpolationMode.BICUBIC)
            pad_h, pad_w = size - new_height, size - new_width
            tensor = transforms.pad(tensor, [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2])
        tensor = transforms.normalize(tensor, mean, std)
        output = model(tensor, tokenizer(prompts).to(device))
        return (output["image_features"] @ output["text_features"].T).diagonal()
    return score, {"model": "HPS v2.1", "base": base, "checkpoint": checkpoint,
                   "checkpoint_sha256": sha256_file(checkpoint), "scale": "feature inner product"}
