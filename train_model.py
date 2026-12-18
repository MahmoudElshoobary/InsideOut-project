"""
Train a custom Convolutional Neural Network (CNN) on the FER-2013 dataset
for Facial Emotion Recognition.

Expected dataset structure (from Kaggle: msambare/fer2013):
    data/fer2013/
        train/
            angry/
            disgust/
            fear/
            happy/
            neutral/
            sad/
            surprise/
        test/
            angry/
            ...

Usage:
    python train_model.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models

import config


def build_cnn(num_classes: int = len(config.EMOTIONS)) -> tf.keras.Model:
    """Build a 4-block CNN tailored for 48x48 grayscale facial emotion images."""
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(0.06, 0.06),
        ],
        name="data_augmentation",
    )

    inputs = layers.Input(shape=config.IMG_SHAPE, name="face_input")
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    x = data_augmentation(x)

    # Block 1: Low-level edges and textures
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2: Local facial parts (eyes, eyebrows, mouth corners)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3: Higher-level expression patterns
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    # Block 4: Deep expression features
    x = layers.Conv2D(512, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EmotionCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_class_weights(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    """Compute balanced class weights to handle FER-2013 class imbalance."""
    counts = []
    for name in class_names:
        class_folder = train_dir / name
        num_files = sum(1 for f in class_folder.iterdir() if f.is_file())
        counts.append(max(num_files, 1))

    total = sum(counts)
    num_classes = len(class_names)
    weights = {idx: total / (num_classes * count) for idx, count in enumerate(counts)}
    print("Class distribution & weights:")
    for idx, (name, count) in enumerate(zip(class_names, counts)):
        print(f"  {name:10s}: {count:5d} images | weight = {weights[idx]:.2f}")
    return weights


def save_training_curves(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Save accuracy and loss plots for the project report."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {output_path}")


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save normalized confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Normalized Confusion Matrix (FER-2013 Test)",
        ylabel="True Emotion",
        xlabel="Predicted Emotion",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_norm.max() / 2.0
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm_norm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {output_path}")


def main() -> None:
    train_dir = config.DATA_DIR / "train"
    test_dir = config.DATA_DIR / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"FER-2013 dataset not found!\n"
            f"Please download 'msambare/fer2013' from Kaggle and extract it to:\n"
            f"  {config.DATA_DIR}\n"
            f"So that both '{train_dir}' and '{test_dir}' exist."
        )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=config.EMOTIONS,
        color_mode="grayscale",
        image_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        seed=42,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=config.EMOTIONS,
        color_mode="grayscale",
        image_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    class_weights = compute_class_weights(train_dir, config.EMOTIONS)

    model = build_cnn(num_classes=len(config.EMOTIONS))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Save plots & evaluation report
    save_training_curves(history, config.RESULTS_DIR / "training_curves.png")

    y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    y_probs = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=config.EMOTIONS, digits=3))
    save_confusion_matrix(
        y_true, y_pred, config.EMOTIONS, config.RESULTS_DIR / "confusion_matrix.png"
    )
    print(f"\nBest model saved to: {config.MODEL_PATH}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
