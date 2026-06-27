# Insta AI Video Detector

A small browser app that estimates whether a short video looks AI-generated.

## Run

```powershell
python -m http.server 8765
```

Then open:

```text
http://127.0.0.1:8765/index.html
```

Or double-click `start.bat`.

## Notes

- Direct `.mp4` URLs and uploaded video files work best.
- Instagram Reel page URLs often block browser video/frame access. If a Reel URL does not load, download the Reel first and use the upload box.
- The confidence score is a screening estimate based on frame flicker, texture smoothness, edge stability, and color banding. It is not forensic proof.

## Train MobileNetV2 Model

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Prepare images like this:

```text
dataset/
  train/
    real/
    ai/
  val/
    real/
    ai/
```

You can extract frames from video folders:

```powershell
python extract_frames.py videos\real dataset\train\real --every-seconds 0.5
python extract_frames.py videos\ai dataset\train\ai --every-seconds 0.5
python extract_frames.py videos_val\real dataset\val\real --every-seconds 0.5
python extract_frames.py videos_val\ai dataset\val\ai --every-seconds 0.5
```

Train MobileNetV2:

```powershell
python train_mobilenetv2.py --data dataset --epochs 12 --batch-size 24
```

Predict on a video:

```powershell
python predict_video.py path\to\reel.mp4 --model models\insta_ai_mobilenetv2.keras
```

For better results, collect balanced real and AI examples from the same platforms and quality levels. Avoid training on watermarks or obvious source artifacts, because the model will learn those shortcuts instead of actual generation signals.
