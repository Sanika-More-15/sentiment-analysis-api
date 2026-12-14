# Dockerized Sentiment Analysis API with CI/CD

This project tells whether a sentence is **Positive** or **Negative**.

## Tools Used

- Python, TensorFlow (to train the model)
- LiteRT (to run the model)
- FastAPI (to create the API)
- Pytest (to test it)
- Docker (to package it)
- GitHub Actions (CI/CD)

## How It Works

Push code → Tests run → Docker image is built → Image is saved to GitHub Container Registry

## Run with Docker

```
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## Run without Docker (Windows PowerShell)

Use Python 3.13.

```
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m app.train
uvicorn app.main:app --reload
```

## Try It

Open http://127.0.0.1:8000/docs, choose `POST /predict` and enter:

```json
{"text": "teaching is excellent"}
```

## Run Tests

Train the model first, then run:

```
python -m pytest -v
```

## Note

This is a learning project. The model is trained on only 24 sentences, so it can give wrong results for new sentences.