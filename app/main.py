"""REST API for sentiment prediction."""
import json
import logging
import string
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sentiment-api")

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
SEQUENCE_LENGTH = 8  # must match app/model.py

vocabulary = json.loads((ARTIFACTS / "vocab.json").read_text())
word_index = {word: i for i, word in enumerate(vocabulary)}

interpreter = Interpreter(model_path=str(ARTIFACTS / "model.tflite"))
interpreter.allocate_tensors()
input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]
lock = threading.Lock()  # the interpreter is not thread-safe


def tokenize(text):
    """Same rules as Keras TextVectorization: lowercase, no punctuation, 0=pad, 1=unknown."""
    words = text.lower().translate(str.maketrans("", "", string.punctuation)).split()
    ids = [word_index.get(w, 1) for w in words][:SEQUENCE_LENGTH]
    return np.array([ids + [0] * (SEQUENCE_LENGTH - len(ids))], dtype=np.int64)


def predict_score(text):
    with lock:
        interpreter.set_tensor(input_index, tokenize(text))
        interpreter.invoke()
        return float(interpreter.get_tensor(output_index)[0][0])


app = FastAPI(title="Sentiment Analysis API", version="1.0.0")


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=500)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class PredictResponse(BaseModel):
    sentiment: str
    score: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    score = predict_score(request.text)
    sentiment = "Positive" if score >= 0.5 else "Negative"
    logger.info("prediction=%s score=%.3f", sentiment, score)
    return {"sentiment": sentiment, "score": score}
