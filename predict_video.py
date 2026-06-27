import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras


IMG_SIZE = (224, 224)


def sample_video(video_path: Path, every_seconds: float, max_frames: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, int(round(fps * every_seconds)))
    frames = []
    index = 0

    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if index % frame_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, IMG_SIZE)
            frames.append(resized)
        index += 1

    cap.release()
    if not frames:
        raise RuntimeError("No frames could be sampled from the video.")
    return np.asarray(frames, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Predict AI likelihood for a video.")
    parser.add_argument("video", help="Video file to analyze.")
    parser.add_argument("--model", default="models/insta_ai_mobilenetv2.keras")
    parser.add_argument("--every-seconds", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=40)
    args = parser.parse_args()

    model = keras.models.load_model(args.model)
    frames = sample_video(Path(args.video), args.every_seconds, args.max_frames)
    predictions = model.predict(frames, verbose=0).reshape(-1)
    ai_probability = float(np.mean(predictions))
    confidence = ai_probability if ai_probability >= 0.5 else 1 - ai_probability
    verdict = "likely_ai" if ai_probability >= 0.5 else "likely_real"

    result = {
        "verdict": verdict,
        "ai_probability": round(ai_probability, 4),
        "confidence": round(float(confidence), 4),
        "frames_sampled": int(len(frames)),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
