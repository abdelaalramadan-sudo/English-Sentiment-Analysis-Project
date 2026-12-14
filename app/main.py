from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path("/content/drive/MyDrive/English_Sentiment_Analysis")
MODEL_DIRS = {
    name: PROJECT_DIR / "models" / name / "best_model"
    for name in ["DistilBERT", "BERT", "RoBERTa", "ALBERT", "ELECTRA"]
}
STATIC_DIR = PROJECT_DIR / "app" / "static"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loaded_name = None
tokenizer = None
model = None

app = FastAPI(title="English Sentiment Analysis API")

class PredictionRequest(BaseModel):
    review: str = Field(min_length=1, max_length=10000)
    model_name: Literal["DistilBERT", "BERT", "RoBERTa", "ALBERT", "ELECTRA"] = "DistilBERT"

def load_selected_model(model_name):
    global loaded_name, tokenizer, model

    if loaded_name == model_name:
        return

    model_path = MODEL_DIRS[model_name]
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model files were not found.")

    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.to(device)
        model.eval()
        loaded_name = model_name
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "loaded_model": loaded_name}

@app.post("/predict")
def predict(request: PredictionRequest):
    review = request.review.strip()
    if not review:
        raise HTTPException(status_code=422, detail="Review must not be empty.")

    load_selected_model(request.model_name)

    inputs = tokenizer(
        review,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]

    label_id = int(torch.argmax(probabilities).item())
    label_map = model.config.id2label
    label = label_map.get(label_id, label_map.get(str(label_id), str(label_id)))

    return {
        "model": request.model_name,
        "label": label,
        "confidence": float(probabilities[label_id].item()),
        "probabilities": {
            "negative": float(probabilities[0].item()),
            "positive": float(probabilities[1].item()),
        },
    }

app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
