"""Train the AI-image detector from Hugging Face parquet datasets.

Recipe: a frozen pretrained backbone (CLIP ViT or ImageNet MobileNetV2) turns
each image into an embedding, and a class-balanced logistic regression on top
decides real vs AI. Only that small head is saved (models/insta_ai_image.keras)
plus the backbone name in the metadata; predict_image.py rebuilds the full model.

Training also adds a downscaled + JPEG-recompressed copy of every image, so the
model holds up on reposted / social-media images.

Supported parquet layouts (auto-detected):
  * Defactify / MS COCOAI   Image, Caption, Label_A (1 = AI), Label_B (generator id)
  * class-label datasets    image, label with class names like ["fake", "real"]
  * string-label datasets   image, label ("ai" / "real"), optional generator/source

Example:
    python train_image_classifier.py --backbone clip_vit_base_patch32
"""
import argparse
import glob
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict_image import BACKBONES, build_feature_extractor, load_image_model, prepare_image

DEFACTIFY_GENERATORS = {0: "real (COCO)", 1: "SD 2.1", 2: "SDXL", 3: "SD 3", 4: "DALL-E 3", 5: "Midjourney v6"}
AI_CLASS_NAMES = {"fake", "ai", "ai_generated", "generated", "synthetic"}
CACHE_DIR = Path("image_data/cache")

DEFAULT_TRAIN = [
    "image_data/defactify/validation-*.parquet",
    "image_data/defactify/train-*.parquet",
    "image_data/julienlucas/train-*.parquet",
]
DEFAULT_TEST = [
    "image_data/defactify/test-*.parquet",
    "image_data/julienlucas/test-*.parquet",
    "image_data/benchmark/*.parquet",
]


def detect_layout(pf: pq.ParquetFile):
    schema = pf.schema_arrow
    names = schema.names
    if "Label_A" in names:
        return {"image": "Image", "label": "Label_A", "ai_value": 1, "group": "Caption", "source": "Label_B"}
    if "label" in names and "image" in names:
        layout = {"image": "image", "label": "label", "group": None, "source": None, "real_source": None}
        if pa.types.is_string(schema.field("label").type) or pa.types.is_large_string(schema.field("label").type):
            layout["ai_value"] = "ai"
        else:
            meta = json.loads((schema.metadata or {}).get(b"huggingface", b"{}"))
            classes = meta.get("info", {}).get("features", {}).get("label", {}).get("names", [])
            ai_ids = [i for i, n in enumerate(classes) if n.lower() in AI_CLASS_NAMES]
            if len(ai_ids) != 1:
                raise ValueError(f"Can't tell which class is AI in {classes}")
            layout["ai_value"] = ai_ids[0]
        if "generator" in names:
            layout["source"] = "generator"
            layout["real_source"] = "source" if "source" in names else None
        return layout
    raise ValueError(f"Unknown parquet layout with columns {names}")


def source_names(data, layout, n):
    """Human-readable per-image source (generator name or real-image origin)."""
    if layout["source"] is None:
        return [""] * n
    values = data[layout["source"]]
    if layout["source"] == "Label_B":
        return [DEFACTIFY_GENERATORS.get(int(v), str(v)) for v in values]
    if layout.get("real_source"):
        return [f"real ({s})" if v == "real" else v for v, s in zip(values, data[layout["real_source"]])]
    return [str(v) for v in values]


def degrade(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulate a social-media repost: downscale and recompress as JPEG."""
    image = image.convert("RGB")
    scale = rng.uniform(0.5, 0.8)
    image = image.resize((max(64, int(image.width * scale)), max(64, int(image.height * scale))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=int(rng.integers(60, 80)))
    return Image.open(io.BytesIO(buf.getvalue()))


def featurize(path: str, extractor, backbone: str, degraded: bool = False, batch_size: int = 256):
    """Return features, labels (1 = AI), groups and source names for one parquet file (cached)."""
    path = Path(path)
    cache = CACHE_DIR / f"{backbone}_{path.parent.name}_{path.stem}{'_degraded' if degraded else ''}.npz"
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        d = np.load(cache, allow_pickle=True)
        return d["x"], d["y"], d["g"], d["s"]

    pf = pq.ParquetFile(path)
    layout = detect_layout(pf)
    cols = [c for c in (layout["image"], layout["label"], layout["group"], layout["source"], layout.get("real_source")) if c]
    rng = np.random.default_rng(0)
    feats, labels, groups, sources = [], [], [], []
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        data = batch.to_pydict()
        images = []
        for item in data[layout["image"]]:
            image = Image.open(io.BytesIO(item["bytes"]))
            if degraded:
                image = degrade(image, rng)
            images.append(prepare_image(image))
        n = len(images)
        feats.append(extractor.predict(np.stack(images).astype(np.float32), batch_size=64, verbose=0))
        labels += [int(v == layout["ai_value"]) for v in data[layout["label"]]]
        groups += data[layout["group"]] if layout["group"] else [f"{path.parent.name}/{path.name}:{len(groups) + i}" for i in range(n)]
        sources += source_names(data, layout, n)
        print(f"  {backbone} {path.parent.name}/{path.name}{' (degraded)' if degraded else ''}: {len(labels)} images", flush=True)

    x, y, g, s = np.concatenate(feats), np.asarray(labels), np.asarray(groups), np.asarray(sources)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, y=y, g=g, s=s)
    return x, y, g, s


def make_classifier(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def choose_c(x, y, g, grid, folds=5):
    results = {}
    for c in grid:
        prob = np.zeros(len(y))
        for tr, te in GroupKFold(folds).split(x, y, g):
            prob[te] = make_classifier(c).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        results[c] = {"auc": float(roc_auc_score(y, prob)), "balanced_accuracy": float(balanced_accuracy_score(y, prob >= 0.5))}
        print(f"  C={c:<6} grouped CV AUC {results[c]['auc']:.3f}  balanced acc {results[c]['balanced_accuracy']:.3f}", flush=True)
    best = max(results, key=lambda k: results[k]["auc"])
    return best, results


def evaluate(name, clf, x, y, s):
    prob = clf.predict_proba(x)[:, 1]
    pred = prob >= 0.5
    report = {
        "images": int(len(y)),
        "ai_images": int(y.sum()),
        "auc": float(roc_auc_score(y, prob)),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "real_correct": float((~pred[y == 0]).mean()),
        "ai_correct": float(pred[y == 1].mean()),
    }
    if any(s):
        report["per_source_correct"] = {str(k): float((pred[s == k] == y[s == k]).mean()) for k in np.unique(s)}
    print(
        f"{name}: AUC {report['auc']:.3f}  acc {report['accuracy']:.3f}  balanced acc {report['balanced_accuracy']:.3f}"
        f"  (real correct {report['real_correct']:.3f}, AI caught {report['ai_correct']:.3f})"
    )
    for k, v in report.get("per_source_correct", {}).items():
        print(f"    {k:<24} {v:.3f}")
    return report


def export_head(clf, dim: int, out_path: Path):
    """Save the scaler + logistic regression as a tiny Keras model (embedding in, AI probability out)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    scaler, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    # Fold standardisation into the dense layer: w' = w / sigma, b' = b - sum(w * mu / sigma)
    w = lr.coef_[0] / scaler.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_)
    inputs = keras.Input(shape=(dim,), name="embedding")
    dense = layers.Dense(1, activation="sigmoid", name="ai_probability")
    head = keras.Model(inputs, dense(inputs), name="ai_image_head")
    dense.set_weights([w.reshape(-1, 1).astype(np.float32), np.array([b], np.float32)])
    head.save(out_path)


def check_export(out_path: Path, clf, test_file: str, extractor, n: int = 32):
    """The saved model, run end to end on raw images, must match the sklearn pipeline."""
    pf = pq.ParquetFile(test_file)
    layout = detect_layout(pf)
    batch = next(pf.iter_batches(batch_size=n, columns=[layout["image"]])).to_pydict()[layout["image"]]
    images = np.stack([prepare_image(Image.open(io.BytesIO(item["bytes"]))) for item in batch]).astype(np.float32)
    expected = clf.predict_proba(extractor.predict(images, verbose=0))[:, 1]
    actual = load_image_model(out_path).predict(images, verbose=0).reshape(-1)
    assert np.allclose(actual, expected, atol=2e-3), f"export mismatch: max diff {np.abs(actual - expected).max()}"
    print(f"Export check passed on {n} raw test images (max diff {np.abs(actual - expected).max():.1e}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=BACKBONES, default="clip_vit_base_patch32")
    parser.add_argument("--train", nargs="+", default=DEFAULT_TRAIN)
    parser.add_argument("--test", nargs="*", default=DEFAULT_TEST)
    parser.add_argument("--out", default="models/insta_ai_image.keras")
    parser.add_argument("--C", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03])
    parser.add_argument("--no-degraded-test", action="store_true", help="Skip the simulated social-media repost tests.")
    parser.add_argument("--no-augment", action="store_true", help="Train on clean images only (no recompressed copies).")
    args = parser.parse_args()

    expand = lambda patterns: sorted({p.replace("\\", "/") for pat in patterns for p in glob.glob(pat)})
    train_files, test_files = expand(args.train), expand(args.test)
    if not train_files:
        raise FileNotFoundError(f"No training parquet files match {args.train}")
    overlap = set(train_files) & set(test_files)
    if overlap:
        raise ValueError(f"Files used for both training and testing: {sorted(overlap)}")

    extractor = build_feature_extractor(args.backbone)
    print(f"Extracting {args.backbone} training features from {len(train_files)} files...")
    parts = [featurize(f, extractor, args.backbone) for f in train_files]
    if not args.no_augment:
        # Degraded copies share the original's group, so grouped CV keeps them together.
        parts += [featurize(f, extractor, args.backbone, degraded=True) for f in train_files]
    x, y, g, s = (np.concatenate([p[i] for p in parts]) for i in range(4))
    print(
        f"Training set: {len(y)} images ({int(y.sum())} AI, {int((y == 0).sum())} real)"
        f"{'' if args.no_augment else ', half of them recompressed copies'}"
    )

    print("Choosing regularisation (grouped 5-fold CV)...")
    best_c, cv = choose_c(x, y, g, args.C)
    clf = make_classifier(best_c).fit(x, y)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps({"backbone": args.backbone}), encoding="utf-8")  # needed by the export check
    export_head(clf, x.shape[1], out_path)

    tests = {}
    for f in test_files:
        tx, ty, _, ts = featurize(f, extractor, args.backbone)
        tests[f] = evaluate(f, clf, tx, ty, ts)
        if not args.no_degraded_test:
            dx, dy, _, ds = featurize(f, extractor, args.backbone, degraded=True)
            tests[f + " (downscaled + JPEG 60-80)"] = evaluate(f + " (degraded)", clf, dx, dy, ds)
    if test_files:
        check_export(out_path, clf, test_files[0], extractor)

    metadata = {
        "backbone": args.backbone,
        "class_names": ["real", "ai"],
        "image_size": [224, 224],
        "preprocessing": "EXIF-rotate, RGB, centre-crop to square, Lanczos resize to 224x224",
        "model": f"{args.backbone} (frozen) embedding + class-balanced logistic regression head",
        "output": "sigmoid_ai_probability",
        "train_files": train_files,
        "train_images": int(len(y)),
        "augmentation": None if args.no_augment else "each image also added downscaled (0.5-0.8x) and JPEG-recompressed (q60-80)",
        "C": best_c,
        "cv": {str(k): v for k, v in cv.items()},
        "tests": tests,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model head to {out_path} (backbone: {args.backbone})")


if __name__ == "__main__":
    main()
