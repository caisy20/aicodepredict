import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================
# 1. 模型路径（OSS挂载）
# =========================
MODEL_PATH = "/mnt/data/models/merged"

print(f"🚀 Loading model from: {MODEL_PATH}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

model.eval()

print("✅ Model loaded successfully")

# =========================
# 2. FastAPI服务
# =========================
app = FastAPI()

class Request(BaseModel):
    prompt: str
    max_new_tokens: int = 256

# =========================
# 3. 推理接口
# =========================
@app.post("/generate")
def generate(req: Request):

    messages = [
        {"role": "user", "content": req.prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )

    result = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(result, skip_special_tokens=True)

    return {"response": text}


# =========================
# 4. 启动入口（EAS必须）
# =========================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )