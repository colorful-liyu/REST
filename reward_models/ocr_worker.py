import os
import pickle
import struct
import sys
import traceback
from pathlib import Path

import numpy as np
from Levenshtein import distance
from paddleocr import PaddleOCR
from PIL import Image

def _read_message(stream):
    header = stream.read(8)
    if not header:
        return None
    size = struct.unpack("!Q", header)[0]
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("Incomplete request payload")
    return pickle.loads(payload)


def _write_message(stream, message):
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!Q", len(payload)))
    stream.write(payload)
    stream.flush()


class OCRScorer:
    def __init__(self, use_gpu: bool = False):

        custom_model_path = Path(os.environ.get(
            "REST_OCR_MODEL_ROOT", "~/.cache/rest/rewards/PaddleOCR/whl"
        )).expanduser()
        required = ["det/en/en_PP-OCRv3_det_infer", "rec/en/en_PP-OCRv4_rec_infer",
                    "cls/ch_ppocr_mobile_v2.0_cls_infer"]
        missing = [name for name in required if not (custom_model_path / name).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"Set REST_OCR_MODEL_ROOT to the original PaddleOCR whl directory; "
                f"missing model directories under {custom_model_path}: {missing}"
            )
        self.ocr = PaddleOCR(
            det_model_dir=f"{custom_model_path}/det/en/en_PP-OCRv3_det_infer",
            rec_model_dir=f"{custom_model_path}/rec/en/en_PP-OCRv4_rec_infer",
            cls_model_dir=f"{custom_model_path}/cls/ch_ppocr_mobile_v2.0_cls_infer",
            ocr_version="PP-OCRv4",
            use_angle_cls=False,
            lang="en",
            use_gpu=use_gpu,
            show_log=False,
        )

    def __call__(self, images: list[Image.Image] | list[np.ndarray], prompts: list[str]) -> list[float]:
        if len(images) != len(prompts):
            raise ValueError("Images and prompts must have the same length")

        targets = []
        for prompt in prompts:
            parts = prompt.split('"')
            if len(parts) < 3:
                raise ValueError(f"OCR prompt must contain quoted target text: {prompt}")
            targets.append(parts[1])

        rewards = []
        for img, target in zip(images, targets):
            if isinstance(img, Image.Image):
                img = np.array(img)

            result = self.ocr.ocr(img, cls=False)
            recognized = "".join(line[1][0] for line in result[0] if line[1][1] > 0) if result[0] else ""
            recognized = recognized.replace(" ", "").lower()
            target_norm = target.replace(" ", "").lower()
            if target_norm in recognized:
                dist = 0
            else:
                dist = min(distance(recognized, target_norm), len(target_norm))


            rewards.append(1 - dist / max(len(target), 1))

        return rewards


def main():
    response_fd = int(os.environ["RAM_OCR_WORKER_RESPONSE_FD"])
    response_stream = os.fdopen(response_fd, "wb", buffering=0)
    request_stream = sys.stdin.buffer
    scorer = OCRScorer()

    while True:
        request = _read_message(request_stream)
        if request is None:
            break
        if request.get("cmd") == "shutdown":
            break
        if request.get("cmd") != "score":
            _write_message(response_stream, {"ok": False, "error": f"Unknown command: {request.get('cmd')}"})
            continue

        try:
            scores = scorer(request["images"], request["prompts"])
            _write_message(response_stream, {"ok": True, "scores": scores})
        except Exception as exc:
            _write_message(
                response_stream,
                {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()},
            )


if __name__ == "__main__":
    main()
