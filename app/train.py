"""Train the model, then save it in LiteRT format with its vocabulary."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

from app.model import SEQUENCE_LENGTH, VOCAB_SIZE, build_model

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"


def main():
    tf.keras.utils.set_random_seed(42)

    with open(ROOT / "app" / "data.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    sentences = [r["sentence"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])

    vectorizer = layers.TextVectorization(
        max_tokens=VOCAB_SIZE, output_sequence_length=SEQUENCE_LENGTH
    )
    vectorizer.adapt(sentences)

    model = build_model()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(vectorizer(tf.constant(sentences)), labels, epochs=80, batch_size=2, verbose=0)

    ARTIFACTS.mkdir(exist_ok=True)
    # Convert to LiteRT so the API does not need full TensorFlow in memory.
    with tempfile.TemporaryDirectory() as export_dir:
        model.export(export_dir)
        converter = tf.lite.TFLiteConverter.from_saved_model(export_dir)
        (ARTIFACTS / "model.tflite").write_bytes(converter.convert())
    (ARTIFACTS / "vocab.json").write_text(json.dumps(vectorizer.get_vocabulary()))
    print("Model saved to", ARTIFACTS)


if __name__ == "__main__":
    main()
