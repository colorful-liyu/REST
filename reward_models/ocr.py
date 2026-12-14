import numpy as np
import torch
from Levenshtein import distance
from paddleocr import PaddleOCR
from PIL import Image

class OCRScorer:
    def __init__(self, use_gpu: bool = True):
        self.ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=use_gpu, show_log=False)

    @torch.no_grad()
    def __call__(
        self, images: list[Image.Image] | list[np.ndarray], prompts: list[str]
    ) -> list[float]:
        assert len(images) == len(prompts), "Images and prompts must have the same length"
        # Extract quoted text.
        targets = [prompt.split('"')[1] for prompt in prompts]

        rewards = []
        for img, target in zip(images, targets):
            if isinstance(img, Image.Image):
                img = np.array(img)

            try:
                result = self.ocr.ocr(img, cls=False)
                recognized = "".join(line[1][0] for line in result[0] if line[1][1] > 0) if result[0] else ""
                recognized = recognized.replace(" ", "").lower()
                target_norm = target.replace(" ", "").lower()
                if target_norm in recognized:
                    dist = 0
                else:
                    dist = min(distance(recognized, target_norm), len(target_norm))
            except Exception:
                dist = len(target)

            rewards.append(1 - dist / len(target))

        return rewards
