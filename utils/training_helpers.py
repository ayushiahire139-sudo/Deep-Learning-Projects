"""Shared Keras training callbacks and history plotting helpers."""

import matplotlib.pyplot as plt
import tensorflow as tf


def default_callbacks(patience: int = 5) -> list[tf.keras.callbacks.Callback]:
    """Return standard EarlyStopping and ReduceLROnPlateau callbacks."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
        ),
    ]


def plot_training_history(history: tf.keras.callbacks.History, save_path: str | None = None) -> None:
    """Plot training vs. validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history.get("accuracy", []), label="Train Accuracy")
    axes[0].plot(history.history.get("val_accuracy", []), label="Val Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history.get("loss", []), label="Train Loss")
    axes[1].plot(history.history.get("val_loss", []), label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
