import hashlib

import numpy as np
import torch
from PIL import Image


def generate_with_partial_cfg(pipe, prompt_embeds, neg_embeds, pooled_embeds, neg_pooled,
                              num_steps, cfg_scale, resolution, start_cfg, end_cfg,
                              sigmas=None, generator=None, device=None, dtype=None):
    batch_size = prompt_embeds.shape[0]
    num_channels = pipe.transformer.config.in_channels
    shape = (batch_size, num_channels, resolution // 8, resolution // 8)
    sigmas = sigmas.to(device)
    timesteps = sigmas.to(device) * 1000.0
    if len(sigmas) != num_steps + 1:
        raise ValueError("Expected num_steps + 1 sigmas")
    latents = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    for step_idx, t in enumerate(timesteps[:-1]):
        use_cfg = cfg_scale > 1.0 and start_cfg <= step_idx < end_cfg
        if use_cfg:
            model_input = torch.cat([latents, latents], dim=0)
            all_embeds = torch.cat([neg_embeds.expand(batch_size, -1, -1).to(prompt_embeds.device), prompt_embeds], dim=0)
            all_pooled = torch.cat([neg_pooled.expand(batch_size, -1).to(prompt_embeds.device), pooled_embeds], dim=0)
            t_expand = t.expand(batch_size * 2)
        else:
            model_input, all_embeds, all_pooled = latents, prompt_embeds, pooled_embeds
            t_expand = t.expand(batch_size)
        with torch.no_grad():
            noise_pred = pipe.transformer(
                hidden_states=model_input.to(dtype), timestep=t_expand,
                encoder_hidden_states=all_embeds.to(dtype),
                pooled_projections=all_pooled.to(dtype), return_dict=False,
            )[0].float()
        if use_cfg:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)
        dt = sigmas[step_idx + 1] - sigmas[step_idx]
        latents = latents + noise_pred * dt
    return latents


def decode_latents(pipe, latents):
    lat = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    decoded = pipe.vae.decode(lat.to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pt")


def tensor_to_pil(image):
    # Truncate pixels.
    pixels = (image.float().cpu().numpy().transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels)


def image_filename(image, prompt_set, global_index):
    image_hash = hashlib.md5(image.tobytes()).hexdigest()
    return f"{prompt_set}_{global_index:05d}_{image_hash}.png"
