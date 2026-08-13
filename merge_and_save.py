import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
    ADAPTER_DIR = "./results"
    MERGED_DIR = "./merged_llama_model"

    print("🚀 Loading base tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    print("🚀 Loading base model in bfloat16 precision...")
    # Load base model directly into VRAM/RAM in bfloat16 to avoid precision loss
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    print(f"🚀 Loading LoRA adapter weights from {ADAPTER_DIR}...")
    # Load the PEFT wrapper with the adapters we just trained
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

    print("🔥 Merging adapter weights with base model weights...")
    # Combine the parameters permanently
    merged_model = model.merge_and_unload()

    print(f"💾 Saving standalone merged model to {MERGED_DIR} in .safetensors format...")
    # Save the merged model with safe_serialization=True (.safetensors format)
    merged_model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)

    print("✅ Model merging and serialization completed successfully!")

if __name__ == "__main__":
    main()
