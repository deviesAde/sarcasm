from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Sarcasm Detector API")
templates = Jinja2Templates(directory="templates")

# Load model and tokenizer
MODEL_PATH = "sarcasm_model"
try:
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model path '{MODEL_PATH}' not found.")
        model = None
        tokenizer = None
    else:
        # Load model and tokenizer
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        logger.info("Model and tokenizer loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None
    tokenizer = None

class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="The text to analyze")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(input: TextInput):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Check server logs.")
    
    try:
       
        inputs = tokenizer(input.text, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probs).item()
        confidence = probs[0][predicted_class].item()
        
       
        logger.info(f"Input: {input.text} | Class: {predicted_class} | Confidence: {confidence:.4f}")

        label = "Sarcastic" if predicted_class == 1 else "Not Sarcastic"

        return {
            "label": label,
            "confidence": round(confidence * 100, 2),
            "prob_not_sarcastic": round(probs[0][0].item() * 100, 2),
            "prob_sarcastic": round(probs[0][1].item() * 100, 2),
            "text": input.text
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Error during prediction.")