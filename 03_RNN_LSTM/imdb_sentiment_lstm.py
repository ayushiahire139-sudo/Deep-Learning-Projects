"""IMDB Sentiment Classification using a Bidirectional LSTM (RNN)."""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10_000
MAX_LEN = 200


def build_lstm(vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(max_len,)),
        layers.Embedding(input_dim=vocab_size, output_dim=64),
        layers.Bidirectional(layers.LSTM(32, dropout=0.2)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

    x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding="post", truncating="post")
    x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding="post", truncating="post")

    model = build_lstm()
    model.summary()

    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=5,
        batch_size=64,
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f} | Test Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
