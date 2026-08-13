import math

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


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

    print(f"Loading LoRA adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    # Reconstruct the exact held-out split fine_tune_full.py trained against (90/10,
    # seed=42), so this evaluates only on examples the adapter never saw during training.
    print("Loading full dataset and reproducing the 90/10 train/val split (seed=42)...")
    full_dataset = load_dataset(DATASET_ID, split="train")
    eval_dataset = full_dataset.train_test_split(test_size=0.1, seed=42)["test"]

    print("Computing eval loss / perplexity over held-out examples...")
    losses = []
    with torch.no_grad():
        for example in eval_dataset:
            encoded = tokenizer(
                example["text"],
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(model.device)
            outputs = model(**encoded, labels=encoded["input_ids"])
            losses.append(outputs.loss.item())

    eval_loss = sum(losses) / len(losses)
    perplexity = math.exp(eval_loss)
    print(f"\nHeld-out eval_loss: {eval_loss:.4f}")
    print(f"Held-out perplexity: {perplexity:.4f}")

    print(f"\nQualitative check — generating {NUM_QUALITATIVE_SAMPLES} sample completions...")
    for i, example in enumerate(eval_dataset.select(range(NUM_QUALITATIVE_SAMPLES))):
        # The dataset's "text" field is formatted as "### Human: ... ### Assistant: ...".
        # Feed the model only the human turn and let it generate the assistant reply.
        prompt = example["text"].split("### Assistant:")[0] + "### Assistant:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        generated = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
        completion = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n--- Sample {i + 1} ---")
        print(f"Prompt: {prompt.strip()}")
        print(f"Generated: {completion.strip()}")


if __name__ == "__main__":
    main()
