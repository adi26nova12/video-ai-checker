import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE = (224, 224)
CLASS_NAMES = ["real", "ai"]


def build_datasets(data_dir: Path, batch_size: int):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Expected dataset/train and dataset/val folders with real and ai subfolders."
        )

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
    )


def build_model(learning_rate: float, fine_tune_at: int | None):
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.04),
            layers.RandomZoom(0.08),
            layers.RandomContrast(0.12),
        ],
        name="augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = fine_tune_at is not None

    if fine_tune_at is not None:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="ai_probability")(x)

    model = keras.Model(inputs, outputs, name="insta_ai_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train an AI video-frame detector with MobileNetV2.")
    parser.add_argument("--data", default="dataset", help="Dataset folder containing train/val splits.")
    parser.add_argument("--out", default="models/insta_ai_mobilenetv2.keras", help="Model output path.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--fine-tune-at",
        type=int,
        default=None,
        help="Layer index to start fine-tuning MobileNetV2. Omit to train only the classifier head.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = build_datasets(data_dir, args.batch_size)
    model = build_model(args.learning_rate, args.fine_tune_at)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            out_path,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=4,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    model.save(out_path)

    metadata = {
        "class_names": CLASS_NAMES,
        "image_size": IMG_SIZE,
        "model": "MobileNetV2",
        "output": "sigmoid_ai_probability",
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
    }
    out_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to {out_path}")
    print(f"Saved metadata to {out_path.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
