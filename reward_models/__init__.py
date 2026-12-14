import atexit
import json
import os
import pickle
import struct
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from .reward_ckpt_path import get_pickscore_paths

class Reward(nn.Module, ABC):
    @abstractmethod
    def forward(self, images, prompts):
        pass


class _SubprocessOCRScorer:
    def __init__(self):
        worker_path = os.path.join(os.path.dirname(__file__), "ocr_worker.py")
        response_read_fd, response_write_fd = os.pipe()
        env = os.environ.copy()
        env["RAM_OCR_WORKER_RESPONSE_FD"] = str(response_write_fd)
        self.process = subprocess.Popen(
            [sys.executable, worker_path],
            stdin=subprocess.PIPE,
            pass_fds=(response_write_fd,),
            env=env,
        )
        os.close(response_write_fd)
        self.response_stream = os.fdopen(response_read_fd, "rb", buffering=0)
        self.lock = threading.Lock()
        atexit.register(self.close)

    @staticmethod
    def _write_message(stream, message):
        payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        stream.write(struct.pack("!Q", len(payload)))
        stream.write(payload)
        stream.flush()

    @staticmethod
    def _read_message(stream):
        header = stream.read(8)
        if not header:
            return None
        size = struct.unpack("!Q", header)[0]
        payload = stream.read(size)
        if len(payload) != size:
            raise EOFError("Incomplete response from OCR worker")
        return pickle.loads(payload)

    def __call__(self, images, prompts):
        if self.process.poll() is not None:
            raise RuntimeError(f"OCR worker exited with code {self.process.returncode}")
        with self.lock:
            self._write_message(self.process.stdin, {"cmd": "score", "images": images, "prompts": prompts})
            response = self._read_message(self.response_stream)
        if response is None:
            raise RuntimeError("OCR worker closed without returning scores")
        if not response.get("ok", False):
            raise RuntimeError(f"OCR worker failed: {response.get('error')}\n{response.get('traceback', '')}")
        return response["scores"]

    def close(self):
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        try:
            self._write_message(process.stdin, {"cmd": "shutdown"})
            process.stdin.close()
            process.wait(timeout=5)
        except Exception:
            process.terminate()


class OCR(Reward):
    def __init__(self):
        super().__init__()
        if os.environ.get("RAM_OCR_SUBPROCESS", "1") == "0":
            from .ocr import OCRScorer

            self.scorer = OCRScorer()
        else:
            self.scorer = _SubprocessOCRScorer()

    def forward(self, images, prompts):
        device = images.device
        np_images = (images * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        scores = self.scorer(list(np_images), prompts)
        return torch.tensor(scores, dtype=torch.float32, device=device)


class PickScore(Reward):
    def __init__(self):
        super().__init__()
        from transformers import CLIPModel, CLIPProcessor

        processor_path, model_path = get_pickscore_paths()
        self.processor = CLIPProcessor.from_pretrained(processor_path)
        self.model = CLIPModel.from_pretrained(model_path)

    def forward(self, images, prompts):
        device = images.device

        images = (images * 255).round().clamp(0, 255).to(torch.uint8)
        images = images.permute(0, 2, 3, 1)
        images = images.numpy(force=True)
        pil_images = [Image.fromarray(img) for img in images]

        image_inputs = self.processor(
            images=pil_images, padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        image_inputs = {k: v.to(device) for k, v in image_inputs.items()}

        text_inputs = self.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

        image_embs = self.model.get_image_features(**image_inputs)
        if hasattr(image_embs, "pooler_output"):
            image_embs = image_embs.pooler_output
        elif hasattr(image_embs, "image_embeds"):
            image_embs = image_embs.image_embeds
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)

        text_embs = self.model.get_text_features(**text_inputs)
        if hasattr(text_embs, "pooler_output"):
            text_embs = text_embs.pooler_output
        elif hasattr(text_embs, "text_embeds"):
            text_embs = text_embs.text_embeds
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)

        logit_scale = self.model.logit_scale.exp()
        scores = logit_scale * (text_embs @ image_embs.T)
        scores = scores.diag()

        scores = scores / 26

        return scores


class Geneval(Reward):

    def __init__(self, metadata_path=None):
        super().__init__()
        from .gen_eval import GenevalEvaluator

        if metadata_path is None:
            metadata_path = Path(__file__).resolve().parent.parent / "prompts/geneval/metadata.jsonl"
        self.prompt_to_metadata: dict[str, dict] = {}
        with open(metadata_path, "r") as f:
            for line in f:
                entry = json.loads(line.strip())
                prompt = entry.get("prompt")
                if prompt:
                    self.prompt_to_metadata[prompt] = entry

        self.evaluator = GenevalEvaluator()

    def forward(self, images, prompts, only_strict=True):
        metadata = []
        for prompt in prompts:
            meta = self.prompt_to_metadata.get(prompt)
            if meta is None:
                raise ValueError(
                    f"Prompt not found in geneval metadata: '{prompt}'. "
                    f"Make sure you're using prompts from geneval_train.txt or geneval_test.txt."
                )
            metadata.append(meta)

        self.evaluator.to(images.device)
        np_images = (images * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        pil_images = [Image.fromarray(img) for img in np_images]

        result = self.evaluator(pil_images, metadata, only_strict=only_strict)

        if only_strict:
            return torch.tensor(result, dtype=torch.float32, device=images.device).clamp(0.0, 1.0)
        return {k: torch.tensor(v, dtype=torch.float32, device=images.device) for k, v in result.items()}
