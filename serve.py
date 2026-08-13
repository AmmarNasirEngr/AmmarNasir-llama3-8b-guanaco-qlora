from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MERGED_MODEL_DIR = "./merged_llama_model"

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading merged model from {MERGED_MODEL_DIR}...")
    state["tokenizer"] = AutoTokenizer.from_pretrained(MERGED_MODEL_DIR)
    state["model"] = AutoModelForCausalLM.from_pretrained(
        MERGED_MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    state["model"].eval()
    print("Model loaded, ready to serve.")
    yield
    state.clear()


app = FastAPI(title="PEFT Fine-Tuned Llama-3 Server", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.7


class GenerateResponse(BaseModel):
    generated_text: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    tokenizer = state["tokenizer"]
    model = state["model"]

    inputs = tokenizer(request.prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=request.temperature > 0,
            temperature=max(request.temperature, 1e-5),
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_text = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return GenerateResponse(generated_text=generated_text)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
