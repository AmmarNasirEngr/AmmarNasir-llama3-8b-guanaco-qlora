# Results

Base model: `meta-llama/Meta-Llama-3-8B-Instruct` · Dataset: `timdettmers/openassistant-guanaco` · Method: QLoRA (4-bit NF4, LoRA r=16/alpha=32 on q/k/v/o_proj)

---

*Sections 1–5 are the pipeline-validation run (smoke test) — kept as a record that the pipeline was verified before the full run. Section 6 is the production run and section 7 is the headline result.*

## 1. Pipeline-validation smoke-test run (`fine_tune.py`)

Config: `train[:1000]` subset, `max_steps=100`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `learning_rate=2e-4`, `optim=paged_adamw_8bit`, `bf16=True`, `max_length=512`.

Output: `results/checkpoint-100/` (adapter saved as `.safetensors`)

| Step | Epoch | Loss | Entropy | Mean Token Acc. | Grad Norm | Learning Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 10  | 0.16  | 1.4777 | 1.3549 | 0.6594 | 0.359 | 1.82e-4 |
| 20  | 0.32  | 1.2792 | 1.2786 | 0.6843 | 0.342 | 1.62e-4 |
| 30  | 0.48  | 1.3583 | 1.3592 | 0.6687 | 0.318 | 1.42e-4 |
| 40  | 0.64  | 1.3234 | 1.3751 | 0.6677 | 0.354 | 1.22e-4 |
| 50  | 0.80  | 1.2913 | 1.3085 | 0.6807 | 0.393 | 1.02e-4 |
| 60  | 0.96  | 1.3408 | 1.3795 | 0.6678 | 0.326 | 8.20e-5 |
| 70  | 1.112 | 1.2251 | 1.2461 | 0.6906 | 0.426 | 6.20e-5 |
| 80  | 1.272 | 1.2225 | 1.2783 | 0.6906 | 0.375 | 4.20e-5 |
| 90  | 1.432 | 1.1786 | 1.2159 | 0.6987 | 0.383 | 2.20e-5 |
| 100 | 1.592 | 1.3270 | 1.3315 | 0.6758 | 0.396 | 2.00e-6 |

Loss trended down noisily (1.48 → ~1.33, with dips to ~1.18–1.22), consistent with a short smoke-test run on a small subset — confirms the QLoRA training loop is correctly wired end-to-end.

---

## 2. Model merge (`merge_and_save.py`)

Status: **completed successfully.**

- Loaded base model in bf16, applied the `results/` adapter, ran `merge_and_unload()`.
- Output: `merged_llama_model/` — standalone `.safetensors` model (~15GB, `model.safetensors`) + tokenizer files. No `merged_llama_model` existed before this run.

---

## 3. Evaluation (`evaluate.py`)

Held-out set: `train[1000:1200]` (200 examples never seen during training — the smoke test only used `train[:1000]`).

| Metric | Value |
|---|---|
| Held-out `eval_loss` | **1.3020** |
| Held-out perplexity | **3.6767** |

### Qualitative samples (held-out prompts → model generations)

**Sample 1**
- Prompt: *"¿Cómo describirías la interpretación geométrica del gradiente de una función vectorial?"*
- Generated: *"La interpretación geométrica del gradiente de una función vectorial es una forma de entender cómo el gradiente de una función de varios variables se relaciona con la dirección en la que la función aumenta o disminuye más rápidamente en cada punto. En matemáticas, el gradiente de una función vectorial es un vector que apunta en la dirección en la que la función aumenta más rápidamente en cada punto..."*

**Sample 2**
- Prompt: *"Estoy desarrollando mi tesis de grado, ¿podrías ayudarme a redactar la introducción?"*
- Generated: *"Claro, estaré encantado de ayudarte. Para redactar la introducción de tu tesis de grado, necesito saber un poco más sobre tu proyecto. Por favor, proporciona los siguientes detalles: Título de tu tesis, Objetivo principal, Campo de estudio, Contexto..."*

**Sample 3**
- Prompt: *"Actúa como diseñador, ¿Cuál es el tipo de letra más adecuado para una publicación de comida en redes sociales?"*
- Generated: *"Para una publicación de comida en redes sociales, te recomiendo utilizar un tipo de letra alegre y colorido, como Arial o Comic Sans... Sin embargo, si deseas un tipo de letra más formal, puedes utilizar un tipo de letra serif, como Times New Roman o Georgia..."*

All three generations are fluent and on-topic (the held-out slice happened to land on Spanish-language examples, which the model handled correctly).

---

## 4. Deployment smoke test (`serve.py`)

FastAPI server loading `merged_llama_model/`, tested locally on `http://127.0.0.1:8000`.

- `GET /health` → `{"status": "ok", "model_loaded": true}`
- `POST /generate` with `{"prompt": "What is parameter-efficient fine-tuning?", "max_new_tokens": 80}` →

  > "Parameter-efficient fine-tuning is a technique used in deep learning to adapt a pre-trained model to a new task without fine-tuning the entire model. This approach is particularly useful when the pre-trained model is large or computationally expensive to fine-tune, and the new task is related to the original task. The idea behind parameter-efficient fine-tuning is to only update a subset of the..."

Note: the merged bf16 model (~15GB) exceeds the free VRAM on the 16GB RTX 4090 Laptop GPU used here, so `transformers`/`accelerate` automatically offloaded part of the model to CPU (`device_map="auto"`). Inference still worked correctly, just slower than a pure-GPU run. Server was stopped after the smoke test.

---

## 5. Pipeline-validation base vs. fine-tuned comparison (`compare_base_vs_finetuned.py`)

Answers "is the LoRA adapter actually helping?" by evaluating the *same* base weights with the adapter disabled vs. enabled, on the *same* held-out set (`train[1000:1200]`) used in section 3.

| Model | eval_loss | Perplexity |
|---|---:|---:|
| Base (no adapter) | 1.8173 | 6.1553 |
| Fine-tuned (LoRA)  | **1.3020** | **3.6767** |

**Perplexity dropped from 6.16 → 3.68 (−40%) with the adapter enabled — the fine-tune is measurably improving fit to this dataset's distribution, not just riding on the base model's existing instruct-tuning.**

### Qualitative side-by-side (same held-out prompts)

**Sample 1** — *"¿Cómo describirías la interpretación geométrica del gradiente de una función vectorial?"*
- Base: generic textbook-style explanation ("Imagina que estás en un valle...").
- Fine-tuned: similarly correct, phrased more directly in terms of partial derivatives — comparable quality, different phrasing.

**Sample 2** — *"Estoy desarrollando mi tesis de grado, ¿podrías ayudarme a redactar la introducción?"*
- Base: asks a clarifying question back and starts inventing its own thesis topic (drifts into a self-authored "### Human:" turn about air pollution — a sign of the base model rambling past a natural stopping point).
- Fine-tuned: directly produces a usable thesis-introduction template with bracketed placeholders — more aligned with the "just help me write it" instruction-following style in the training data.

**Sample 3** — *"Actúa como diseñador, ¿Cuál es el tipo de letra más adecuado para una publicación de comida en redes sociales?"*
- Base: recommends fonts (Futura, Montserrat) with generic branding rationale.
- Fine-tuned: organizes the answer by use case (elegant vs. colorful posts) with concrete font pairings — a slightly more structured, actionable answer.

Net takeaway: the adapter isn't just memorizing — it shifts response style toward more direct, structured instruction-following (matching Guanaco's style) and lowers held-out perplexity by 40%. This is a genuine, positive fine-tuning effect, on top of an already-capable instruct base model.

---

## 6. Full-scale production training (`fine_tune_full.py`) — completed

Config: full `train` split with a 90/10 train/val split (8,861 train / 985 eval), `num_train_epochs=1`, cosine LR schedule, `weight_decay=0.01`, periodic eval every 100 steps, `save_total_limit=3`, `load_best_model_at_end=True`, TensorBoard logging to `results_full/`.

**554 total steps, ~1h 22min on the RTX 4090 Laptop GPU.**

| Step | Epoch | Held-out eval_loss | eval_mean_token_accuracy |
|---:|---:|---:|---:|
| 100 | 0.18 | 1.329 | 0.671 |
| 200 | 0.36 | 1.317 | 0.673 |
| 300 | 0.54 | 1.309 | 0.674 |
| 400 | 0.72 | 1.305 | 0.675 |
| 500 | 0.90 | 1.303 | 0.675 |
| 554 (final) | 1.00 | **1.3033** | **0.675** |

Output: `results_full/adapter_model.safetensors` — the production LoRA adapter. Eval loss decreases smoothly and plateaus roughly 40% through the epoch, suggesting the model has largely converged on this dataset at this LoRA config within one epoch.

---

## 7. Full-scale base vs. fine-tuned comparison (`compare_base_vs_finetuned.py`) — headline result

Same methodology as section 5, run against `results_full/` on its actual held-out split (985 examples, reconstructed with the same `seed=42` used in training).

| Model | eval_loss | Perplexity |
|---|---:|---:|
| Base (no adapter) | 1.8619 | 6.4360 |
| **Fine-tuned (LoRA, full run)** | **1.3651** | **3.9162** |

**Perplexity dropped from 6.44 → 3.92 (−39.1%) with the adapter enabled** — reproducing the ~40% improvement seen in the pipeline-validation run (section 5) on an independent held-out set, confirming the effect is consistent.

### Qualitative side-by-side (3 held-out prompts)

**Sample 1 (Spanish)** — *"Me gradué hace poco de la carrera de medicina, ¿me podrías aconsejar...?"*
- Base: longer, more generic career-advice framing.
- Fine-tuned: tighter, direct numbered list of concrete steps.

**Sample 2 (Russian)** — *"Самый великий человек из всех живших на планете?"*
- Base: answers **in English** despite the Russian prompt.
- Fine-tuned: correctly answers **in Russian**, naming Einstein with a specific rationale — matches the prompt's language, unlike the base model.

**Sample 3 (English)** — *"Compose a professional email... [chef job application]"*
- Base: longer, more templated email.
- Fine-tuned: shorter, closer to a ready-to-send draft.

Net takeaway: the production adapter reproduces the pipeline-validation adapter's perplexity improvement and additionally shows correct prompt-language matching (Russian → Russian) on the held-out set — a stronger instruction-following signal than seen in the smaller pipeline-validation sample.
