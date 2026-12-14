# REST

Joint RAM teacher and 8/4-step student training for SD3.5 Medium, with image generation and reward scoring.

## Prepare the repository

Two large files are stored as binary parts in this repository. Before installation or evaluation, restore them with:

```bash
python restore_large_files.py
```

The script verifies file sizes and SHA-256 checksums and keeps the parts. All other source files retain their original contents.

## Install and train

Use Python 3.10/3.11 and CUDA compatible with PyTorch 2.6. Run from this directory:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-eval.txt  # Extra reward models.
python -m pip install -e '.[ocr]'               # OCR dependencies.
python -m pip install -e '.[geneval]'           # GenEval dependencies.
```

GenEval requires MMCV compatible with your CUDA/PyTorch installation.

| Config | Steps | Reward | Updates |
| --- | ---: | --- | ---: |
| `configs/pickscore_ram_8step.yaml` | 8 | PickScore | 500 |
| `configs/pickscore_ram_4step.yaml` | 4 | PickScore | 1000 |
| `configs/ocr_ram_8step.yaml` | 8 | OCR + PickScore | 300 |
| `configs/geneval_ram_8step.yaml` | 8 | GenEval + PickScore | 300 |

```bash
bash train.sh configs/pickscore_ram_8step.yaml
bash train.sh configs/pickscore_ram_4step.yaml
python scripts/dual_training_sd3.py configs/pickscore_ram_4step.yaml --dry-run
```

Training defaults to 8 GPUs. Set `REST_NUM_PROCESSES` to change the process count. Use `--model_name /path/to/sd3.5-medium --save_dir outputs/my_run` for local weights and custom output. `--init_from` loads weights; `--resume_from` restores a compatible full checkpoint. Outputs include logs, validation images, and `checkpoints/checkpoint-*/`.

## Test trained models

Download the [pretrained checkpoints](ckpt/README.md) and follow the instructions there to run the released `.bin` files directly.

For adapters in SafeTensors format, place the Student EMA LoRA weights at:

```text
models/rest-8step/adapter_model.safetensors
models/rest-4step/adapter_model.safetensors
```

Named `.bin` / `.safetensors` files and full checkpoints containing `lora_student_old/` are also supported. Set `--model /path/to/sd3.5-medium` for a local base model. Match the YAML `lora_rank` and `lora_alpha` to the supplied weights (defaults: 32/64).

```bash
CUDA_VISIBLE_DEVICES=0 bash test.sh --config configs/test_8step.yaml --checkpoint models/rest-8step
CUDA_VISIBLE_DEVICES=0 bash test.sh --config configs/test_4step.yaml --checkpoint models/rest-4step
```

Test configs contain fixed sigmas and use DrawBench (1000 prompts), CFG=1, 512px, bf16, batch size 8, and batch seed `42 + start index`. Edit `evaluation.prompt_sets` for custom prompts. Use `--dry-run` to check inputs and `--output-dir` for a fresh output directory.

For a merged Diffusers model, use `--model models/merged-model --base-model`. Outputs are `images/*.png`, `manifest.csv`, and `generation_config.json`.

## Reward scoring

```bash
bash score.sh --input outputs/test8 --metrics pickscore
bash score.sh --input outputs/test4 --metrics pickscore
CUDA_VISIBLE_DEVICES=0 bash score.sh --input outputs/test8 --metrics pickscore hpsv2 aesthetic imagereward clipscore
bash score.sh --input outputs/test8 --metrics deqa --deqa-url http://127.0.0.1:8085/
```

`--input` accepts a generation directory or `manifest.csv`. Results are per-image `scores.csv` and aggregate `summary.json` under `metrics_<names>/`. Options include `--output-dir`, `--prompt-set drawbench`, and `--batch-size 4`. Compare models with identical prompts, generation settings, and reward weights.

| Reward | Definition |
| --- | --- |
| PickScore | Text/image matching logit; training uses logit `/26`. |
| HPSv2 | HPS v2.1 text/image feature dot product. |
| Aesthetic | CLIP ViT-L/14 features and the bundled aesthetic MLP. |
| ImageReward | `ImageReward-v1.0` reward. |
| CLIPScore | CLIP ViT-L/14 matching logit `/30`. |
| DeQA | Image quality score from an existing JPEG/pickle service. |
| OCR / GenEval | Training rewards via `--metrics ocr` or `geneval`; GenEval returns a continuous reward. |

Score OCR/GenEval on their task prompts; use `--prompt-set specific` for mixed outputs. Models download on first use. For offline weights, set `REST_PICKSCORE_MODEL`, `REST_PICKSCORE_PROCESSOR`, `REST_EVAL_CLIP_MODEL`, `REST_HPS_CLIP_WEIGHT`, `REST_HPS_CHECKPOINT`, `REST_AESTHETIC_MLP`, or `REST_IMAGEREWARD_MODEL`. OCR uses English PaddleOCR models; GenEval paths are configured in `reward_models/reward_ckpt_path.py`.
