# 🧠 Sarcasm Detector Web App

A lightweight, high-contrast web-based sarcasm detection system powered by a fine-tuned Transformer model. This app features a bold **Neo-Brutalist** design to match the "funny" nature of sarcasm.

## 🚀 Project Overview

Sarcasm detection is a challenging Natural Language Processing (NLP) task because sarcasm often involves contextual contrast between literal meaning and intended meaning. 

This project:
- Fine-tunes a Transformer-based model for binary sarcasm classification.
- Provides a robust REST API using **FastAPI**.
- Features a stunning **Yellow & Black** Neo-Brutalist web interface.
- Returns real-time prediction labels and confidence scores with smooth animations.

## 🏗️ Architecture

```mermaid
graph TD
    A[Frontend: HTML/CSS/JS] -->|POST /predict| B[FastAPI Backend]
    B --> C[Transformers Model]
    C --> B
    B -->|JSON Result| A
```

## 📂 Project Structure

```text
sarcasm-detector/
│
├── app.py              # FastAPI Backend with logic & error handling
├── requirements.txt    # Project dependencies
├── sarcasm_model/      # Fine-tuned model files (config, weights, tokenizer)
└── templates/
    └── index.html      # Neo-Brutalist Frontend
```

## 🧪 Example Predictions

- **Input:** *"Oh great, another Monday morning meeting 🙄"*
- **Output:** `Sarcastic (99.89%)`

- **Input:** *"I love this song."*
- **Output:** `Not Sarcastic (99.86%)`

## 🛠️ Installation

### 1️⃣ Clone Repository
```bash
git clone https://github.com/yourusername/sarcasm-detector.git
cd sarcasm-detector
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the server:
```bash
uvicorn app:app --reload
```

Open your browser at:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

## 📊 Model Details

- **Task:** Binary Text Classification
- **Classes:** 
    - `0` → Not Sarcastic 😇
    - `1` → Sarcastic 🙄
- **Base:** Fine-tuned Transformer model.

## 🎯 Features

- ✅ **Real-time Prediction:** Fast inference.
- ✅ **Confidence Score:** See how sure the AI is.
- ✅ **Neo-Brutalist UI:** Bold, high-contrast, and funny animations.
- ✅ **Error Handling:** Robust backend validation.

## 🔮 Future Improvements

- Token-level attention visualization.
- Multi-class sentiment detection.
- Docker containerization for easy deployment.
