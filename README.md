# Llama-3-8B QLoRA Fine-Tuning on OpenAssistant-Guanaco

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c)
![PEFT](https://img.shields.io/badge/PEFT-QLoRA-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Author:** Ammar Nasir — AI Engineer

A parameter-efficient fine-tuning (QLoRA) pipeline that adapts **Meta-Llama-3-8B-Instruct** to the **OpenAssistant-Guanaco** instruction-following dataset — from 4-bit quantized training through evaluation to a deployable local inference API. Built and run end-to-end on a single consumer GPU (RTX 4090 Laptop, 16GB VRAM) via WSL 2.

## Headline result

Full-scale training (1 epoch over the entire ~9.8K-example dataset) produced the adapter below. It was validated against the *same base model with the adapter disabled*, on identical held-out data (a 985-example, never-trained-on 10% split):

| Model | Held-out eval_loss | Perplexity |
|---|---:|---:|
| Base (no adapter) | 1.8619 | 6.4360 |
| **Fine-tuned (LoRA, full run)** | **1.3651** | **3.9162** |

**−39% perplexity** from the adapter alone — confirming the fine-tune produces a real, measurable improvement rather than riding on the base model's existing instruction-tuning. This mirrors the ~40% improvement already seen in the initial 100-step pipeline-validation run (see the Report), so the result is consistent, not a fluke of one run. Full methodology and qualitative examples in [`Llama3-Guanaco-QLoRA-FineTuning-Report.md`](Llama3-Guanaco-QLoRA-FineTuning-Report.md).

## Try the fine-tuned adapter

The LoRA adapter is published on the Hugging Face Hub: **[HF_USERNAME/llama-3-8b-guanaco-qlora](https://huggingface.co/HF_USERNAME/llama-3-8b-guanaco-qlora)** *(placeholder — link will be live once uploaded)*.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4"),
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, "HF_USERNAME/llama-3-8b-guanaco-qlora")
```

## What's in this repo

| File | Purpose |
|---|---|
| [`fine_tune.py`](fine_tune.py) | Smoke-test QLoRA training run (1K examples, 100 steps) — verifies the pipeline end-to-end |
| [`fine_tune_full.py`](fine_tune_full.py) | Full-scale production training (full dataset, 1 epoch, train/val split, TensorBoard logging) |
| [`merge_and_save.py`](merge_and_save.py) | Merges the trained LoRA adapter into the base model, saved as a standalone `.safetensors` model |
| [`evaluate.py`](evaluate.py) | Held-out perplexity + qualitative generation for a trained adapter |
| [`compare_base_vs_finetuned.py`](compare_base_vs_finetuned.py) | Head-to-head perplexity/qualitative comparison of base vs. fine-tuned model |
| [`serve.py`](serve.py) | FastAPI server (`/health`, `/generate`) for local inference against the merged model |
| [`Llama3-Guanaco-QLoRA-FineTuning-Report.md`](Llama3-Guanaco-QLoRA-FineTuning-Report.md) | Full write-up: dataset, QLoRA config, training, evaluation, comparison, deployment |

## Method

- **Base model**: `meta-llama/Meta-Llama-3-8B-Instruct`, loaded in 4-bit NF4 (`bitsandbytes`) — cuts base VRAM footprint from ~16GB to ~5.5GB.
- **Adapter**: LoRA (`r=16`, `alpha=32`, dropout `0.05`) on `q_proj`/`k_proj`/`v_proj`/`o_proj` — trains <1% of total parameters.
- **Dataset**: [`timdettmers/openassistant-guanaco`](https://huggingface.co/datasets/timdettmers/openassistant-guanaco), a cleaned OASST1 subset of multilingual, general-purpose instruction-following conversations (~9.8K train / ~518 test examples).
- **Trainer**: TRL's `SFTTrainer`, `paged_adamw_8bit` optimizer, bf16 compute.

## Setup

Requires WSL 2 (Ubuntu) with GPU passthrough — deep learning binaries (CUDA, Triton, bitsandbytes) need Linux.

```bash
wsl python3 -m venv venv
wsl ./venv/bin/pip install -r requirements.txt
wsl ./venv/bin/python -m huggingface_hub.cli.hf auth login   # accept the Llama-3 license on Hugging Face first
```

## Usage

```bash
wsl ./venv/bin/python fine_tune.py              # smoke-test training run
wsl ./venv/bin/python merge_and_save.py         # merge adapter into a standalone model
wsl ./venv/bin/python evaluate.py               # held-out perplexity + qualitative check
wsl ./venv/bin/python compare_base_vs_finetuned.py  # base vs. fine-tuned comparison
wsl ./venv/bin/python serve.py                  # local inference API on :8000
```

See [`Llama3-Guanaco-QLoRA-FineTuning-Report.md`](Llama3-Guanaco-QLoRA-FineTuning-Report.md) for the full results and methodology.

## License

MIT — see [LICENSE](LICENSE).
