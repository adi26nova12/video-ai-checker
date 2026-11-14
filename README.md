# Insta AI Video Detector

A local web application and CLI tool that estimates whether **videos** (Instagram Reels, TikToks, Shorts) and **images** are AI-generated, using MobileNetV2 features with a separate trained model for each.

## Features

- **Video & Image Upload**: Drag-and-drop a video (MP4, MOV, WEBM, MKV, AVI) or an image (JPG, PNG, WEBP, BMP, GIF, TIFF); the server picks the right model automatically.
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

### Predict Images
```powershell
python predict_image.py path/to/photo.jpg
python predict_image.py path/to/folder
```

---

## Training the Model on Dataset

To retrain the model on all videos located in `videos/`:
```powershell
python train_video_classifier.py --videos videos
```

This extracts MobileNetV2 feature embeddings across sampled frames, runs stratified k-fold cross-validation, and saves the weights to `models/insta_ai_mobilenetv2.keras`.

## Training the Image Model

The image model is trained on public Hugging Face datasets, downloaded as parquet files into `image_data/` (git-ignored):

| Use | Dataset | Files |
| --- | --- | --- |
| Training | [Defactify / MS COCOAI](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset): real COCO photos vs SD 2.1, SDXL, SD 3, DALL-E 3, Midjourney v6 | `data/validation-0000{0,1}-of-00002.parquet` → `image_data/defactify/validation-0000{0,1}.parquet` |
| Test | Same dataset, held-out test split | `data/test-00000-of-00008.parquet` → `image_data/defactify/test-00000.parquet` |
| Test (other source) | [julienlucas/midjourney-dalle-sd-dataset](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset) (MIT) | `data/test-00000-of-00001.parquet` → `image_data/julienlucas/test-00000.parquet` |

```powershell
python train_image_classifier.py
python export_image_samples.py   # optional: held-out sample images for the web UI
```

Images are centre-cropped to a square before resizing, because most generators output square images and most photos are not, so squashing them would let the model learn the aspect ratio instead of real AI traces. Results on held-out test images are saved in `models/insta_ai_image_mobilenetv2.metadata.json`.

## Limitations

- The video model was trained on 66 videos; expect roughly 75% accuracy on new videos.
- The image model's real photos all come from COCO (everyday snapshots), so it tends to flag polished, professional photos as AI. Accuracy is about 77% (balanced) on the COCOAI test set but only about 63% on a different dataset.
- Scores are screening estimates, not forensic proof.
