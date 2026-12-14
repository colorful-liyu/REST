from __future__ import annotations

import json
import math
import struct
from pathlib import Path


def model_timesteps(sigmas):
    def f32(value):
        return struct.unpack('f', struct.pack('f', value))[0]
    return [int(f32(f32(value) * 1000)) for value in sigmas]


def schedule_from_sigmas(sigmas, timesteps, steps):
    if (not isinstance(sigmas, list) or len(sigmas) != steps + 1
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in sigmas)
            or sigmas[0] != 1 or sigmas[-1] != 0
            or not all(a > b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError('NFT sigmas must strictly decrease from 1.0 to 0.0 with num_steps + 1 entries')
    expected = model_timesteps(sigmas[:-1])
    if timesteps is None:
        timesteps = expected
    if (not isinstance(timesteps, list) or any(type(value) is not int for value in timesteps)
            or timesteps != expected):
        raise ValueError('NFT model_timesteps must match integer sigma * 1000')
    return dict(student_model_timesteps=timesteps,
                start_sigmas=[float(value) for value in sigmas[:-1]],
                end_sigmas=[float(value) for value in sigmas[1:]])


def load_schedule(path, steps):
    saved = json.loads(Path(path).read_text())
    vectors = ('columns', 'end_columns', 'teacher_model_timesteps', 'teacher_sigmas',
               'student_model_timesteps', 'start_sigmas', 'end_sigmas')
    if not isinstance(saved, dict) or any(not isinstance(saved.get(key), list) for key in vectors):
        raise ValueError('Incomplete NFT schedule')
    for key in vectors:
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in saved[key]):
            raise ValueError(f'Invalid NFT schedule vector: {key}')
    for key in ('columns', 'end_columns', 'teacher_model_timesteps', 'student_model_timesteps'):
        if any(value != int(value) for value in saved[key]):
            raise ValueError(f'NFT schedule requires integer {key}')
        saved[key] = [int(value) for value in saved[key]]
    columns, ends = saved['columns'], saved['end_columns']
    sigmas, times = saved['teacher_sigmas'], saved['teacher_model_timesteps']
    if (steps not in (4, 8) or len(columns) != steps or len(ends) != steps
            or len(sigmas) != 11 or len(times) != 10 or columns[0] != 0
            or not all(0 <= column < 10 for column in columns)
            or not all(a < b for a, b in zip(columns, columns[1:]))
            or ends != columns[1:] + [10]):
        raise ValueError('Invalid NFT teacher/student interval columns')
    if (sigmas[0] != 1 or sigmas[-1] != 0 or not all(0 <= value <= 1 for value in sigmas)
            or not all(a > b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError('Invalid NFT teacher sigma grid')
    if times != model_timesteps(sigmas[:-1]):
        raise ValueError('NFT teacher timesteps disagree with sigmas')
    if saved['student_model_timesteps'] != [times[column] for column in columns]:
        raise ValueError('NFT student timesteps disagree with teacher columns')
    for key, indices in (('start_sigmas', columns), ('end_sigmas', ends)):
        if len(saved[key]) != steps or any(abs(a - sigmas[b]) > 1e-7 for a, b in zip(saved[key], indices)):
            raise ValueError(f'NFT {key} disagree with teacher columns')
    return saved


def verify_schedule(pipe, saved):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    scheduler.set_timesteps(10, device='cpu')
    sigmas = scheduler.sigmas.detach().float()
    times = (sigmas[:-1] * 1000).to(torch.long)
    if 'teacher_sigmas' not in saved:
        starts = torch.tensor(saved['start_sigmas'], dtype=torch.float32)
        columns = (starts[:, None] - sigmas[None, :-1]).abs().argmin(dim=1)
        if (not torch.allclose(starts, sigmas[columns], atol=1e-7, rtol=0)
                or not torch.equal(times[columns], torch.tensor(saved['student_model_timesteps']))
                or int(columns[0]) != 0 or not bool((columns[1:] > columns[:-1]).all())):
            raise ValueError('NFT config grid does not match the active model scheduler')
        return
    if (not torch.equal(times, torch.tensor(saved['teacher_model_timesteps'], dtype=torch.long))
            or not torch.allclose(sigmas, torch.tensor(saved['teacher_sigmas'], dtype=torch.float32),
                                  atol=1e-7, rtol=0)):
        raise ValueError('NFT saved grid does not match the active model scheduler')


def generate_images(pipe, embeds, pooled, cfg, generator):
    import torch
    from rest_nft.sampling import sample_student_euler
    saved = cfg['nft_schedule']
    images, _ = sample_student_euler(
        pipe, embeds, pooled,
        model_timesteps=torch.tensor(saved['student_model_timesteps'], dtype=torch.long),
        start_sigmas=torch.tensor(saved['start_sigmas'], dtype=torch.float32),
        end_sigmas=torch.tensor(saved['end_sigmas'], dtype=torch.float32),
        resolution=cfg['resolution'], generator=generator)
    return images


def tensor_to_pil(image):
    import numpy as np
    from PIL import Image
    array = image.detach().float().cpu().numpy().transpose(1, 2, 0)
    return Image.fromarray((array.clip(0, 1) * 255).round().astype(np.uint8))
