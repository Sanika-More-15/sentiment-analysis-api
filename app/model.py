"""Transformer encoder model, shared by training and the API."""
import tensorflow as tf
from tensorflow.keras import layers

SEQUENCE_LENGTH = 8
VOCAB_SIZE = 1000
EMBED_DIM = 16
NUM_HEADS = 2
FF_DIM = 32


class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_embedding = layers.Embedding(vocab_size, embed_dim)
        self.position_embedding = layers.Embedding(max_len, embed_dim)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[-1], delta=1)
        return self.token_embedding(x) + self.position_embedding(positions)


class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(0.1)
        self.dropout2 = layers.Dropout(0.1)

    def call(self, x, training=False):
        attention_output = self.dropout1(self.attention(x, x), training=training)
        out1 = self.norm1(x + attention_output)
        ffn_output = self.dropout2(self.ffn(out1), training=training)
        return self.norm2(out1 + ffn_output)


def build_model():
    inputs = layers.Input(shape=(SEQUENCE_LENGTH,), dtype=tf.int64)
    x = TokenAndPositionEmbedding(SEQUENCE_LENGTH, VOCAB_SIZE, EMBED_DIM)(inputs)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)
