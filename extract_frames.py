import argparse
from pathlib import Path

import cv2


def extract_frames(video_path: Path, output_dir: Path, every_seconds: float, max_frames: int | None):
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, int(round(fps * every_seconds)))
    saved = 0
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % frame_interval == 0:
            stem = video_path.stem.replace(" ", "_")
            out_file = output_dir / f"{stem}_{index:06d}.jpg"
            cv2.imwrite(str(out_file), frame)
            saved += 1
            if max_frames is not None and saved >= max_frames:
                break
        index += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description="Extract training frames from videos.")
    parser.add_argument("input", help="Video file or folder of videos.")
    parser.add_argument("output", help="Output image folder, for example dataset/train/ai.")
    parser.add_argument("--every-seconds", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    videos = [input_path] if input_path.is_file() else sorted(
        path for path in input_path.iterdir() if path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi"}
    )

    total = 0
    for video in videos:
        saved = extract_frames(video, Path(args.output), args.every_seconds, args.max_frames)
        print(f"{video.name}: saved {saved} frames")
        total += saved
    print(f"Total frames saved: {total}")


if __name__ == "__main__":
    main()
