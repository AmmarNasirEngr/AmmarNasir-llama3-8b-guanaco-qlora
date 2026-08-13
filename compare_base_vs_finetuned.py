import math

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def compute_perplexity(model, tokenizer, dataset, max_length):
    losses = []
    with torch.no_grad():
        for example in dataset:
            encoded = tokenizer(
                example["text"],
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            outputs = model(**encoded, labels=encoded["input_ids"])
            losses.append(outputs.loss.item())
    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(avg_loss)


def generate(model, tokenizer, prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
    ADAPTER_DIR = "./results_full"
    DATASET_ID = "timdettmers/openassistant-guanaco"

    NUM_QUALITATIVE_SAMPLES = 3
    MAX_LENGTH = 512

    print(f"Loading tokenizer and base model ({BASE_MODEL_ID}) in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    print(f"Attaching LoRA adapter from {ADAPTER_DIR}...")
    # Loading the adapter on top of the same base weights (rather than loading the base
    # model twice) lets us flip between "base" and "fine-tuned" via disable_adapter(),
    # which is much faster than a second full model load.
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    # Reconstruct the exact held-out split fine_tune_full.py trained against (90/10,
    # seed=42), so this evaluates only on examples the adapter never saw during training.
    print("Loading full dataset and reproducing the 90/10 train/val split (seed=42)...")
    full_dataset = load_dataset(DATASET_ID, split="train")
    eval_dataset = full_dataset.train_test_split(test_size=0.1, seed=42)["test"]

    print("Computing perplexity — base model (adapter disabled)...")
    with model.disable_adapter():
        base_loss, base_ppl = compute_perplexity(model, tokenizer, eval_dataset, MAX_LENGTH)

    print("Computing perplexity — fine-tuned model (adapter enabled)...")
    ft_loss, ft_ppl = compute_perplexity(model, tokenizer, eval_dataset, MAX_LENGTH)

    print("\n=== Perplexity comparison (same held-out set) ===")
    print(f"{'Model':<20}{'eval_loss':>12}{'perplexity':>14}")
    print(f"{'Base (no adapter)':<20}{base_loss:>12.4f}{base_ppl:>14.4f}")
    print(f"{'Fine-tuned (LoRA)':<20}{ft_loss:>12.4f}{ft_ppl:>14.4f}")
    delta = base_ppl - ft_ppl
    verdict = "IMPROVED" if delta > 0 else "NO IMPROVEMENT / WORSE"
    print(f"Perplexity delta (base - fine-tuned): {delta:+.4f}  => {verdict}")

    print(f"\n=== Qualitative comparison ({NUM_QUALITATIVE_SAMPLES} samples) ===")
    for i, example in enumerate(eval_dataset.select(range(NUM_QUALITATIVE_SAMPLES))):
        prompt = example["text"].split("### Assistant:")[0] + "### Assistant:"
        with model.disable_adapter():
            base_gen = generate(model, tokenizer, prompt)
        ft_gen = generate(model, tokenizer, prompt)

        print(f"\n--- Sample {i + 1} ---")
        print(f"Prompt: {prompt.strip()}")
        print(f"Base:       {base_gen.strip()}")
        print(f"Fine-tuned: {ft_gen.strip()}")


if __name__ == "__main__":
    main()
