# Stage 1: train with full TensorFlow
FROM python:3.13-slim AS train
WORKDIR /srv
COPY requirements-train.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt
COPY app ./app
RUN python -m app.train

# Stage 2: small runtime image without TensorFlow
FROM python:3.13-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY --from=train /srv/artifacts ./artifacts
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
