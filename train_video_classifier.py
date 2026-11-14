"""Train the AI-video detector directly from video folders.

Uses a frozen ImageNet MobileNetV2 as a feature extractor and fits a logistic
regression on top, weighting frames so every video counts equally. With only a
few dozen videos per class this generalises far better than fine-tuning a CNN.

The result is saved as a normal Keras model (frames in, AI probability out), so
predict_video.py and server.py use it unchanged.

Expected layout (any split folders under --videos are pooled):

    videos/
      train/ai/*.mp4   train/real/*.mp4
      val/ai/*.mp4     val/real/*.mp4
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from predict_video import IMG_SIZE, sample_video

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
CLASS_NAMES = ["real", "ai"]


def load_videos(videos_dir: Path, every_seconds: float, max_frames: int):
    paths = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.parent.name in CLASS_NAMES)
    if not paths:
        raise FileNotFoundError(f"No videos found under {videos_dir}/<split>/(ai|real)/")
    frames, labels, groups, names = [], [], [], []
    for idx, path in enumerate(paths):
        sampled = sample_video(path, every_seconds, max_frames)
        frames.append(sampled.astype(np.uint8))
        labels += [CLASS_NAMES.index(path.parent.name)] * len(sampled)
        groups += [idx] * len(sampled)
        names.append(str(path.relative_to(videos_dir)))
        print(f"{names[-1]}: {len(sampled)} frames", flush=True)
    return np.concatenate(frames), np.asarray(labels), np.asarray(groups), names


def build_backbone():
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="frame_rgb_0_255")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", pooling="avg", input_shape=IMG_SIZE + (3,))
    base.trainable = False
    x = base(x, training=False)
    return keras.Model(inputs, x, name="mobilenetv2_features")


def video_weights(groups):
    w = 1.0 / np.bincount(groups)[groups]
    return w * len(w) / w.sum()


def fit_classifier(features, labels, groups, c):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    clf.fit(features, labels, logisticregression__sample_weight=video_weights(groups))
    return clf


def cross_validate(features, labels, groups, c, folds, repeats):
    vids = np.unique(groups)
    vy = np.array([labels[groups == v][0] for v in vids])
    aucs, accs = [], []
    for seed in range(repeats):
        vprob = np.zeros(len(vids))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(vids, vy):
            trm = np.isin(groups, vids[tr])
            clf = fit_classifier(features[trm], labels[trm], groups[trm], c)
            for i in te:
                m = groups == vids[i]
                vprob[i] = clf.predict_proba(features[m])[:, 1].mean()
        aucs.append(roc_auc_score(vy, vprob))
        accs.append(float(((vprob >= 0.5) == vy).mean()))
    return float(np.mean(aucs)), float(np.mean(accs))


def export_model(backbone, clf, out_path: Path):
    scaler, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    # Fold standardisation into the dense layer: w' = w / sigma, b' = b - sum(w * mu / sigma)
    w = lr.coef_[0] / scaler.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_)
    head = layers.Dense(1, activation="sigmoid", name="ai_probability")
    outputs = head(backbone.output)
    head.set_weights([w.reshape(-1, 1).astype(np.float32), np.array([b], np.float32)])
    model = keras.Model(backbone.input, outputs, name="insta_ai_mobilenetv2")
    model.save(out_path)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", default="videos")
    parser.add_argument("--out", default="models/insta_ai_mobilenetv2.keras")
    parser.add_argument("--every-seconds", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--C", type=float, default=0.01, help="Inverse regularisation strength.")
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    frames, labels, groups, names = load_videos(Path(args.videos), args.every_seconds, args.max_frames)
    n_ai = len({g for g, l in zip(groups, labels) if l == 1})
    print(f"{len(names)} videos ({n_ai} ai, {len(names) - n_ai} real), {len(frames)} frames", flush=True)

    backbone = build_backbone()
    features = backbone.predict(frames.astype(np.float32), batch_size=32, verbose=0)

    cv_auc, cv_acc = cross_validate(features, labels, groups, args.C, args.folds, args.repeats)
    print(f"Video-level {args.folds}-fold CV x{args.repeats}: AUC {cv_auc:.3f}, accuracy {cv_acc:.3f}")

    clf = fit_classifier(features, labels, groups, args.C)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = export_model(backbone, clf, out_path)

    # Sanity check: exported Keras model must match the sklearn pipeline.
    check = model.predict(frames[:64].astype(np.float32), verbose=0).reshape(-1)
    assert np.allclose(check, clf.predict_proba(features[:64])[:, 1], atol=1e-3), "export mismatch"

    metadata = {
        "class_names": CLASS_NAMES,
        "image_size": list(IMG_SIZE),
        "model": "MobileNetV2 (frozen ImageNet features) + logistic regression head",
        "output": "sigmoid_ai_probability",
        "trained_on_videos": names,
        "frames": int(len(frames)),
        "C": args.C,
        "cv": {"folds": args.folds, "repeats": args.repeats, "video_auc": cv_auc, "video_accuracy": cv_acc},
    }
    out_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
