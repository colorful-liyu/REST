# REST checkpoints

[Download the four SD3.5 Medium LoRA checkpoints from Google Drive](https://drive.google.com/drive/folders/1GQ-lUSj9zvBE3KbsG1c_-XiInxAnjvHJ?usp=sharing)

Save the desired files in `models/` with their original names. After [setting up REST](../README.md), run the matching command from the repository root.

```bash
bash test.sh --config configs/test_4step.yaml --checkpoint models/pickscore_ram_4step.bin --output-dir outputs/pickscore4
bash test.sh --config configs/test_8step.yaml --checkpoint models/pickscore_ram_8step_student_ema.bin --output-dir outputs/pickscore8
bash test.sh --config configs/test_8step.yaml --checkpoint models/ocr_ram_8step.bin --output-dir outputs/ocr8
bash test.sh --config configs/test_8step.yaml --checkpoint models/geneval_ram_8step.bin --output-dir outputs/geneval8
```

The test configs use DrawBench prompts by default. Set `evaluation.prompt_sets` to change the prompt set.

## Verify downloads

Each file is 37,691,010 bytes. Run `shasum -a 256 models/*.bin` to compare the hashes.

| Checkpoint | SHA-256 |
| --- | --- |
| `geneval_ram_8step.bin` | `aa4bc72fa65c9283f90ba11b0e26ae1611580a1fe0efeea6198b63303e99e6ae` |
| `ocr_ram_8step.bin` | `144b5bcf368dd5a46c68a29c357ae2763cd288f97544fd6ecdfa3b7a70be6893` |
| `pickscore_ram_4step.bin` | `5570410f48388af688c341e2a3f80dd84fdec6d89e93eeef66a1cee16e178b4f` |
| `pickscore_ram_8step_student_ema.bin` | `020a8594c30eb18b007ef4d3f6580017f50d1b83419effdec1da012e7ff8c51c` |
