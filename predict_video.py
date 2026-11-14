import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from tensorflow import keras

IMG_SIZE = (224, 224)
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_MODEL_CACHE = {}


def get_model(model_path: Path | str):
    resolved = Path(model_path).resolve()
    if resolved not in _MODEL_CACHE:
        _MODEL_CACHE[resolved] = keras.models.load_model(resolved)
    return _MODEL_CACHE[resolved]


def sample_video(video_path: Path, every_seconds: float = 0.5, max_frames: int = 40):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, int(round(fps * every_seconds)))
    frames = []
    index = 0

    while len(frames) < max_frames:
        if not cap.grab():
            break
        if index % frame_interval == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
            frames.append(resized)
        index += 1

    cap.release()
    if not frames:
        raise RuntimeError("No frames could be sampled from the video.")
    return np.asarray(frames, dtype=np.float32)


def predict_video(
    video_path: Path | str,
    model_path: Path | str = "models/insta_ai_mobilenetv2.keras",
    model=None,
    every_seconds: float = 0.5,
    max_frames: int = 40,
):
    video_path = Path(video_path)
    if model is None:
        model = get_model(model_path)

    frames = sample_video(video_path, every_seconds, max_frames)
    predictions = model.predict(frames, verbose=0).reshape(-1)
    ai_probability = float(np.mean(predictions))
    confidence = ai_probability if ai_probability >= 0.5 else 1.0 - ai_probability
    verdict = "likely_ai" if ai_probability >= 0.5 else "likely_real"

    return {
        "file": video_path.name,
        "path": str(video_path),
        "verdict": verdict,
        "ai_probability": round(ai_probability, 4),
        "confidence": round(float(confidence), 4),
        "frames_sampled": int(len(frames)),
    }


def test_samples(
    sample_videos: list[Path | str],
    model_path: Path | str = "models/insta_ai_mobilenetv2.keras",
):
    model = get_model(model_path)
    results = []
    print(f"\nRunning predictions with model: {model_path}\n" + "-" * 75)
    print(f"{'Filename':<30} | {'Verdict':<12} | {'AI Prob':<8} | {'Conf':<6} | {'Frames'}")
    print("-" * 75)

    for item in sample_videos:
        p = Path(item)
        if not p.exists():
            print(f"Skipping {p} (file not found)")
            continue
        try:
            res = predict_video(p, model=model)
            results.append(res)
            v_disp = "AI" if res["verdict"] == "likely_ai" else "REAL"
            print(
                f"{res['file']:<30} | {v_disp:<12} | {res['ai_probability']*100:>6.1f}% | {res['confidence']*100:>5.1f}% | {res['frames_sampled']:>4}"
            )
        except Exception as err:
            print(f"{p.name:<30} | ERROR: {err}")

    print("-" * 75)
    return results


def find_default_samples(base_dir: Path | str = "videos"):
    base = Path(base_dir)
    samples = []
    # Collect sample AI and real videos
    for split in ["val", "train"]:
        for cat in ["ai", "real"]:
            folder = base / split / cat
            if folder.exists():
                vids = sorted(p for p in folder.glob("*") if p.suffix.lower() in VIDEO_EXTS)
                samples.extend(vids[:2])  # pick top 2 from each available
    return samples


def main():
    parser = argparse.ArgumentParser(description="Predict AI likelihood for uploaded video(s).")
    parser.add_argument("videos", nargs="*", help="Video file(s) to analyze.")
    parser.add_argument("--model", default="models/insta_ai_mobilenetv2.keras", help="Model path")
    parser.add_argument("--every-seconds", type=float, default=0.5, help="Sampling interval in seconds")
    parser.add_argument("--max-frames", type=int, default=40, help="Maximum frames to sample per video")
    parser.add_argument("--test-samples", action="store_true", help="Run test on dataset sample videos")
    parser.add_argument("--dir", help="Directory of videos to predict")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: model file '{model_path}' not found.", file=sys.stderr)
        sys.exit(1)

    if args.test_samples:
        samples = find_default_samples()
        if not samples:
            print("No sample videos found in videos/ directory.", file=sys.stderr)
            sys.exit(1)
        test_samples(samples, model_path=model_path)
        return

    if args.dir:
        dir_path = Path(args.dir)
        vids = sorted(p for p in dir_path.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
        if not vids:
            print(f"No video files found in {dir_path}", file=sys.stderr)
            sys.exit(1)
        test_samples(vids, model_path=model_path)
        return

    if not args.videos:
        parser.print_help()
        print("\nTip: Use --test-samples to test available dataset examples.")
        sys.exit(0)

    if len(args.videos) == 1:
        res = predict_video(
            Path(args.videos[0]),
            model_path=model_path,
            every_seconds=args.every_seconds,
            max_frames=args.max_frames,
        )
        print(json.dumps(res, indent=2))
    else:
        test_samples(args.videos, model_path=model_path)


if __name__ == "__main__":
    main()
