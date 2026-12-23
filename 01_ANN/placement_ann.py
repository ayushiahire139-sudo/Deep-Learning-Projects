"""Student Placement Prediction using an ANN (adapted from DL practical).

Expects a local CSV file (default: 'placement.csv') containing columns:
    - cgpa
    - resume_score
    - placed (0 or 1)
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(input_dim: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main(csv_path: str = "placement.csv") -> None:
    path = Path(csv_path)
    if not path.is_file():
        print(f"Dataset not found: {path.resolve()}")
        print("Place 'placement.csv' with columns ['cgpa', 'resume_score', 'placed'] and rerun.")
        return

    data = pd.read_csv(path)
    X = data[["cgpa", "resume_score"]]
    y = data["placed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_model(X_train_scaled.shape[1])
    model.summary()

    model.fit(
        X_train_scaled,
        y_train,
        epochs=50,
        validation_data=(X_test_scaled, y_test),
        verbose=1,
    )

    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f} | Test Accuracy: {accuracy:.4f}")

    new_student = pd.DataFrame([[8.5, 7.8]], columns=["cgpa", "resume_score"])
    prob = float(model.predict(scaler.transform(new_student), verbose=0)[0][0])
    print(f"Sample Prediction Probability: {prob:.4f} -> {'Placed' if prob > 0.5 else 'Not Placed'}")


if __name__ == "__main__":
    main()
