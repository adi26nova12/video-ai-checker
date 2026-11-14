"""Train the AI-image detector from Hugging Face parquet datasets.

Same recipe as the video model: frozen ImageNet MobileNetV2 features plus a
class-balanced logistic-regression head, exported as a plain Keras model
(224x224 RGB in, AI probability out) that predict_image.py / server.py load.

Supported parquet layouts (auto-detected):
  * Defactify / MS COCOAI   columns Image, Caption, Label_A (1 = AI), Label_B (generator)
  * real/fake class label   columns image, label with class names like ["fake", "real"]

Example:
    python train_image_classifier.py \
        --train image_data/defactify/validation-*.parquet \
        --test image_data/defactify/test-00000.parquet image_data/julienlucas/test-00000.parquet
"""
import argparse
import glob
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict_image import prepare_image
from train_video_classifier import build_backbone, export_model

DEFACTIFY_GENERATORS = {0: "real (COCO)", 1: "SD 2.1", 2: "SDXL", 3: "SD 3", 4: "DALL-E 3", 5: "Midjourney v6"}
CACHE_DIR = Path("image_data/cache")


def detect_layout(pf: pq.ParquetFile):
    names = pf.schema_arrow.names
    if "Label_A" in names:
        return {"image": "Image", "label": "Label_A", "ai_value": 1, "group": "Caption", "source": "Label_B"}
    if "label" in names and "image" in names:
        meta = json.loads(pf.schema_arrow.metadata.get(b"huggingface", b"{}"))
        classes = meta.get("info", {}).get("features", {}).get("label", {}).get("names", [])
        ai_names = [i for i, n in enumerate(classes) if n.lower() in {"fake", "ai", "ai_generated", "generated", "synthetic"}]
        if len(ai_names) != 1:
            raise ValueError(f"Can't tell which class is AI in {classes}")
        return {"image": "image", "label": "label", "ai_value": ai_names[0], "group": None, "source": None}
    raise ValueError(f"Unknown parquet layout with columns {names}")


def degrade(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulate a social-media repost: downscale and recompress as JPEG."""
    image = image.convert("RGB")
    scale = rng.uniform(0.5, 0.8)
    image = image.resize((max(64, int(image.width * scale)), max(64, int(image.height * scale))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=int(rng.integers(60, 80)))
    return Image.open(io.BytesIO(buf.getvalue()))


def featurize(path: str, backbone, degraded: bool = False, batch_size: int = 256):
    """Return features, labels (1 = AI), groups and source ids for one parquet file (cached)."""
    path = Path(path)
    cache = CACHE_DIR / f"{path.parent.name}_{path.stem}{'_degraded' if degraded else ''}.npz"
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        d = np.load(cache, allow_pickle=True)
        return d["x"], d["y"], d["g"], d["s"]

    pf = pq.ParquetFile(path)
    layout = detect_layout(pf)
    cols = [c for c in (layout["image"], layout["label"], layout["group"], layout["source"]) if c]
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
        feats.append(backbone.predict(np.stack(images).astype(np.float32), batch_size=64, verbose=0))
        labels += [int(v == layout["ai_value"]) for v in data[layout["label"]]]
        groups += data[layout["group"]] if layout["group"] else [f"{path.name}:{len(groups) + i}" for i in range(len(images))]
        sources += data[layout["source"]] if layout["source"] else [-1] * len(images)
        print(f"  {path.name}{' (degraded)' if degraded else ''}: {len(labels)} images", flush=True)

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
        results[c] = {"auc": roc_auc_score(y, prob), "balanced_accuracy": balanced_accuracy_score(y, prob >= 0.5)}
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
    if (s >= 0).any():
        report["per_source_correct"] = {
            DEFACTIFY_GENERATORS.get(int(k), str(k)): float((pred[s == k] == y[s == k]).mean()) for k in np.unique(s)
        }
    print(
        f"{name}: AUC {report['auc']:.3f}  acc {report['accuracy']:.3f}  balanced acc {report['balanced_accuracy']:.3f}"
        f"  (real correct {report['real_correct']:.3f}, AI caught {report['ai_correct']:.3f})"
    )
    for k, v in report.get("per_source_correct", {}).items():
        print(f"    {k:<16} {v:.3f}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", default=["image_data/defactify/validation-*.parquet"])
    parser.add_argument("--test", nargs="*", default=["image_data/defactify/test-*.parquet", "image_data/julienlucas/test-*.parquet"])
    parser.add_argument("--out", default="models/insta_ai_image_mobilenetv2.keras")
    parser.add_argument("--C", type=float, nargs="+", default=[0.001, 0.003, 0.01])
    parser.add_argument("--no-degraded-test", action="store_true", help="Skip the simulated social-media repost test.")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Train on clean images only (default also adds downscaled + JPEG-recompressed copies, "
        "which makes the model much more robust to reposted/social-media images).",
    )
    args = parser.parse_args()

    expand = lambda patterns: sorted({p for pat in patterns for p in glob.glob(pat)})
    train_files, test_files = expand(args.train), expand(args.test)
    if not train_files:
        raise FileNotFoundError(f"No training parquet files match {args.train}")

    backbone = build_backbone()
    print("Extracting training features...")
    parts = [featurize(f, backbone) for f in train_files]
    if not args.no_augment:
        # Degraded copies share the original's caption group, so grouped CV keeps them together.
        parts += [featurize(f, backbone, degraded=True) for f in train_files]
    x, y, g, s = (np.concatenate([p[i] for p in parts]) for i in range(4))
    print(
        f"Training set: {len(y)} images ({int(y.sum())} AI, {int((y == 0).sum())} real)"
        f"{'' if args.no_augment else ', half of them degraded copies'}"
    )

    print("Choosing regularisation (caption-grouped 5-fold CV)...")
    best_c, cv = choose_c(x, y, g, args.C)
    clf = make_classifier(best_c).fit(x, y)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_model(backbone, clf, out_path)

    tests = {}
    for f in test_files:
        tx, ty, _, ts = featurize(f, backbone)
        tests[f] = evaluate(f, clf, tx, ty, ts)
        if not args.no_degraded_test:
            dx, dy, _, ds = featurize(f, backbone, degraded=True)
            tests[f + " (downscaled + JPEG 60-80)"] = evaluate(f + " (degraded)", clf, dx, dy, ds)

    metadata = {
        "class_names": ["real", "ai"],
        "image_size": [224, 224],
        "preprocessing": "EXIF-rotate, RGB, centre-crop to square, Lanczos resize to 224x224",
        "model": "MobileNetV2 (frozen ImageNet features) + class-balanced logistic regression head",
        "output": "sigmoid_ai_probability",
        "train_files": train_files,
        "train_images": int(len(y)),
        "augmentation": None if args.no_augment else "each image also added downscaled (0.5-0.8x) and JPEG-recompressed (q60-80)",
        "C": best_c,
        "cv": {str(k): v for k, v in cv.items()},
        "tests": tests,
    }
    out_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
