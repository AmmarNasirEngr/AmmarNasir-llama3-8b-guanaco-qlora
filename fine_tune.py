import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


def main():
    MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"  
    DATASET_ID = "timdettmers/openassistant-guanaco"   
    OUTPUT_DIR = "./results"
    
    print(f"🚀 Initializing fine-tuning on GPU: {torch.cuda.get_device_name(0)}")

    # Quantization Setup for 4090
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 # Native to Ada Lovelace architectures
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    # LoRA Target Configurations
    peft_config = LoraConfig(
        r=16, 
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    dataset = load_dataset(DATASET_ID, split="train[:1000]") 

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4, 
        learning_rate=2e-4,
        logging_steps=10,
        max_steps=100, 
        bf16=True,     
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
        max_length=512,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=training_args,
    )

    print("🔥 Launching training execution loop...")
    trainer.train()

    print(f"💾 Saving LoRA adapters to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    print("✅ Fine-tuning workflow successfully finalized.")

if __name__ == "__main__":
    main()
