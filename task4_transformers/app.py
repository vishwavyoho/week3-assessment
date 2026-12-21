import torch
import re

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "models" / "distilbert_ticket_model"

tokenizer = AutoTokenizer.from_pretrained(str(model_path))

model = AutoModelForSequenceClassification.from_pretrained(
    str(model_path)
)

model.eval()

app = FastAPI(
    title="Customer Ticket Classification API",
    description="DistilBERT based customer support ticket classifier",
    version="1.0"
)


class TicketRequest(BaseModel):

    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        cleaned = re.sub(
            r"[^a-z0-9\s]", "", value.lower()
        )

        cleaned = " ".join(cleaned.split())

        if not cleaned:
            raise ValueError("Text cannot be empty")

        return cleaned


@app.get("/")
def home():

    return {
        "message": "Customer Ticket Classification API",
        "status": "Running"
    }


@app.post("/predict")
def predict(request: TicketRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    label = model.config.id2label[
        predicted_class.item()
    ]

    return {
        "label": label,
        "confidence": round(confidence.item(), 4)
    }
