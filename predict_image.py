import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
DEFAULT_MODEL = "models/insta_ai_image.keras"
BACKBONES = ("mobilenetv2", "clip_vit_base_patch32", "clip_vit_base_patch16")
# CLIP's per-channel normalisation, as pixel * scale + offset on 0-255 RGB
# (same values as keras_hub's CLIPImageConverter).
CLIP_SCALE = [0.014598426619242919, 0.015007768493717055, 0.014220065717024086]
CLIP_OFFSET = [-1.79226253374815, -1.7520971281645974, -1.4802197687835659]
_MODEL_CACHE = {}


def build_feature_extractor(backbone: str):
    """Frozen feature extractor: 224x224 RGB (0-255 floats) in, one embedding per image out.

    CLIP weights come from the official Keras preset (downloaded once to the
    Kaggle cache), so model files only need to store the small classifier head.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image_rgb_0_255")
    if backbone == "mobilenetv2":
        x = layers.Rescaling(1 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)
        base = keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", pooling="avg", input_shape=IMG_SIZE + (3,)
        )
        base.trainable = False
        features = base(x, training=False)
    elif backbone.startswith("clip_"):
        import keras_hub

        clip = keras_hub.models.CLIPBackbone.from_preset(backbone)
        encoder = clip.vision_encoder
        encoder.trainable = False
        x = layers.Rescaling(scale=CLIP_SCALE, offset=CLIP_OFFSET, name="clip_preprocess")(inputs)
        sequence = encoder({"images": x})
        features = sequence[:, 0, :]  # layer-normed CLS token
    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Choose from {BACKBONES}.")
    return keras.Model(inputs, features, name=f"{backbone}_features")


def load_image_model(model_path: Path | str):
    """Load an image model saved by train_image_classifier.py.

    New models store only the classifier head plus the backbone name in the
    metadata file; older models (no "backbone" in metadata) are full Keras models.
    """
    from tensorflow import keras

    model_path = Path(model_path)
    meta_path = model_path.with_suffix(".metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    backbone = metadata.get("backbone")
    if backbone is None:
        return keras.models.load_model(model_path)
    head = keras.models.load_model(model_path)
    extractor = build_feature_extractor(backbone)
    return keras.Model(extractor.input, head(extractor.output), name=f"ai_image_{backbone}")


def get_model(model_path: Path | str = DEFAULT_MODEL):
    resolved = Path(model_path).resolve()
    if resolved not in _MODEL_CACHE:
        _MODEL_CACHE[resolved] = load_image_model(resolved)
    return _MODEL_CACHE[resolved]


def prepare_image(source) -> np.ndarray:
    """Load an image (path, bytes or PIL image) as a 224x224 RGB uint8 array.

    Centre-crops to a square before resizing instead of squashing the whole
    image, so the aspect ratio can't act as a real-vs-AI shortcut (most
    generators output square images, most photos are not square).
    """
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = ImageOps.fit(image, IMG_SIZE, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    return np.asarray(image, dtype=np.uint8)


def predict_image(image_path: Path | str, model_path: Path | str = DEFAULT_MODEL, model=None):
    image_path = Path(image_path)
    if model is None:
        model = get_model(model_path)

    batch = prepare_image(image_path)[None].astype(np.float32)
    ai_probability = float(model.predict(batch, verbose=0).reshape(-1)[0])
    confidence = ai_probability if ai_probability >= 0.5 else 1.0 - ai_probability

    return {
        "file": image_path.name,
        "media_type": "image",
        "verdict": "likely_ai" if ai_probability >= 0.5 else "likely_real",
        "ai_probability": round(ai_probability, 4),
        "confidence": round(confidence, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict AI likelihood for image(s).")
    parser.add_argument("images", nargs="+", help="Image file(s) or folders to analyze.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"Error: model file '{args.model}' not found. Train it with train_image_classifier.py.", file=sys.stderr)
        sys.exit(1)

    paths = []
    for item in map(Path, args.images):
        if item.is_dir():
            paths += sorted(p for p in item.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        else:
            paths.append(item)

    model = get_model(args.model)
    results = [predict_image(p, model=model) for p in paths]
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2))


if __name__ == "__main__":
    main()
