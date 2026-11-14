# Insta AI Video Detector

A local web application and CLI tool that analyzes short videos (such as Instagram Reels, TikToks, and Shorts) to estimate whether they are AI-generated using MobileNetV2 features.

## Features

- **MP4 & Video File Upload**: Drag-and-drop or select any MP4, MOV, WEBM, MKV, or AVI video file for instant analysis.
- **One-Click Dataset Testing**: Quickly test sample AI and Real reels straight from the web interface or via the CLI.
- **Trained Deep Learning Classifier**: Uses frozen MobileNetV2 features coupled with an optimized logistic regression head (video-level CV AUC ~0.84).
- **Fast In-Memory Inference**: The trained model stays loaded in memory, so each video takes about 1–3 seconds to analyze (longer for big 4K files).
- **Detailed Signals**: View estimated AI probability %, model confidence %, sampled frame count, and verdict.

## Quick Start

1. Start the server:
   ```powershell
   start.bat
   ```
   Or manually:
   ```powershell
   python server.py
   ```

2. Open the web interface in your browser:
   ```text
   http://127.0.0.1:8765/index.html
   ```

3. Drag and drop any `.mp4` file onto the upload zone, or click any of the **Quick Test Examples** to run instant prediction on sample dataset videos.

---

## Command Line Usage

### Test Sample Videos
To run predictions across multiple sample videos from the dataset:
```powershell
python predict_video.py --test-samples
```

### Predict a Specific Video
```powershell
python predict_video.py path/to/video.mp4
```

### Predict All Videos in a Directory
```powershell
python predict_video.py --dir path/to/folder
```

---

## Training the Model on Dataset

To retrain the model on all videos located in `videos/`:
```powershell
python train_video_classifier.py --videos videos
```

This extracts MobileNetV2 feature embeddings across sampled frames, runs stratified k-fold cross-validation, and saves the weights to `models/insta_ai_mobilenetv2.keras`.
