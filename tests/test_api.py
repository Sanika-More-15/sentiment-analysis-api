from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_positive_sentence():
    response = client.post("/predict", json={"text": "this course is very good"})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "Positive"


def test_negative_sentence():
    response = client.post("/predict", json={"text": "this course is boring"})
    assert response.json()["sentiment"] == "Negative"


def test_blank_text_rejected():
    assert client.post("/predict", json={"text": "   "}).status_code == 422
