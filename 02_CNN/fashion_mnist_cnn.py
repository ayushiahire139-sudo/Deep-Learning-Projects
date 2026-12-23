"""Fashion-MNIST Image Classification with a CNN (adapted from DL practical)."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def build_cnn(input_shape: tuple[int, int, int] = (28, 28, 1)) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # Normalize pixel values to [0, 1] and add channel dimension
    x_train = (x_train / 255.0)[..., np.newaxis]
    x_test = (x_test / 255.0)[..., np.newaxis]

    print(f"Train shape: {x_train.shape} | Test shape: {x_test.shape}")

    model = build_cnn()
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=64,
        validation_data=(x_test, y_test),
        callbacks=[early_stop],
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.4f}")

    pred_idx = int(model.predict(x_test[:1], verbose=0).argmax())
    print(f"Predicted: {CLASS_NAMES[pred_idx]} | Actual: {CLASS_NAMES[int(y_test[0])]}")


if __name__ == "__main__":
    main()
