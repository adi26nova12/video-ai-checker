"""Export a few held-out test images as one-click samples for the web UI.

Images are picked at random (fixed seed) from the test parquet files, not
filtered by how well the model does on them, and none were used for training.
They're written to image_data/samples/ (git-ignored) with a samples.json manifest
that server.py reads.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from train_image_classifier import DEFACTIFY_GENERATORS, detect_layout

OUT_DIR = Path("image_data/samples")


def pick(path: Path, per_class: int, rng: np.random.Generator, prefix: str, dataset_name: str):
    pf = pq.ParquetFile(path)
    layout = detect_layout(pf)
    cols = [c for c in (layout["image"], layout["label"], layout["source"]) if c]
    table = pf.read(columns=cols)
    labels = np.asarray(table.column(layout["label"]).to_pylist()) == layout["ai_value"]
    sources = table.column(layout["source"]).to_pylist() if layout["source"] else [None] * len(labels)
    picked = []
    for is_ai in (True, False):
        for idx in rng.choice(np.flatnonzero(labels == is_ai), size=per_class, replace=False):
            item = table.column(layout["image"])[int(idx)].as_py()
            image = Image.open(io.BytesIO(item["bytes"]))
            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format, ".png")
            category = "ai" if is_ai else "real"
            name = f"{prefix}_{category}_{int(idx)}{ext}"
            (OUT_DIR / name).write_bytes(item["bytes"])
            source_id = sources[int(idx)]
            if source_id is not None and is_ai:
                detail = DEFACTIFY_GENERATORS.get(source_id, prefix)
            elif source_id is not None:
                detail = "COCO photo"
            else:
                detail = dataset_name
            label = f"{'AI' if is_ai else 'Real'} Image ({detail})"
            picked.append({
                "id": Path(name).stem,
                "label": label,
                "category": category,
                "file": name,
                "rel_path": f"image_data/samples/{name}",
            })
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defactify", default="image_data/defactify/test-00000.parquet")
    parser.add_argument("--julienlucas", default="image_data/julienlucas/test-00000.parquet")
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*"):
        old.unlink()
    rng = np.random.default_rng(7)
    samples = []
    sources = (
        (args.defactify, "cocoai", "COCOAI test set"),
        (args.julienlucas, "mjdallesd", "MJ/DALL-E/SD test set"),
    )
    for path, prefix, dataset_name in sources:
        if Path(path).exists():
            samples += pick(Path(path), args.per_class, rng, prefix, dataset_name)
    (OUT_DIR / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    for s in samples:
        print(s["label"], "->", s["rel_path"])


if __name__ == "__main__":
    main()
