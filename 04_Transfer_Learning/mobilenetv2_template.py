"""Starter template for image classification using Transfer Learning (MobileNetV2)."""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_transfer_model(num_classes: int, img_size: tuple[int, int] = (224, 224)) -> tf.keras.Model:
    """Build a MobileNetV2-based classifier with a frozen feature extractor."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze pretrained layers for initial training

    inputs = layers.Input(shape=(*img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    return model


if __name__ == "__main__":
    print("Building MobileNetV2 transfer learning template (5 classes)...")
    model = build_transfer_model(num_classes=5)
    model.summary()
