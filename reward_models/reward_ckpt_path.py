import os
from pathlib import Path


def _root():
    return Path(os.path.expandvars(os.environ.get(
        "REST_REWARD_ROOT", "~/.cache/rest/rewards"))).expanduser()


def _path(variable, default):
    return os.path.expanduser(os.path.expandvars(os.environ.get(variable, str(default))))


def get_pickscore_paths() -> tuple[str, str]:
    return (
        _path("REST_PICKSCORE_PROCESSOR", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
        _path("REST_PICKSCORE_MODEL", "yuvalkirstain/PickScore_v1"),
    )


def get_clip_vit_large_path() -> str:
    return _path("REST_GENEVAL_CLIP_PATH", _root() / "clip-vit-large-patch14/ViT-L-14.pt")


def get_mask2former_ckpt_path() -> str:
    return _path("REST_MASK2FORMER_CHECKPOINT", _root() / (
        "mask2former_swin/mask2former_new/"
        "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth"))


def get_mask2former_cfg_name() -> str:
    return os.environ.get("REST_MASK2FORMER_CONFIG", "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco")
