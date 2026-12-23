"""ANN Binary Classification on the built-in Breast Cancer Wisconsin dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models


def build_ann(input_dim: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_ann(X_train_scaled.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.2,
        epochs=40,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )

    loss, acc = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"\nTest Loss: {loss:.4f} | Test Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
