import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
DEFAULT_MODEL = "models/insta_ai_image_mobilenetv2.keras"
_MODEL_CACHE = {}


def get_model(model_path: Path | str = DEFAULT_MODEL):
    from tensorflow import keras

    resolved = Path(model_path).resolve()
    if resolved not in _MODEL_CACHE:
        _MODEL_CACHE[resolved] = keras.models.load_model(resolved)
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
