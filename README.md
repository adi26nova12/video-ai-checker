---
title: Truth Lens
emoji: 🔍
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Detect AI-generated videos and images
---

# Truth Lens

A local web application and CLI tool that estimates whether **videos** (Instagram Reels, TikToks, Shorts) and **images** are AI-generated, with a separate trained model for each: MobileNetV2 features for video frames and CLIP ViT-B/32 features for images.

## Features

- **Video & Image Upload**: Drag-and-drop a video (MP4, MOV, WEBM, MKV, AVI) or an image (JPG, PNG, WEBP, BMP, GIF, TIFF); the server picks the right model automatically.
- **One-Click Dataset Testing**: Quickly test sample AI and Real reels straight from the web interface or via the CLI.
- **Trained Deep Learning Classifiers**: Frozen pretrained features with a logistic regression head. Video: MobileNetV2, video-level CV AUC ~0.84. Images: CLIP ViT-B/32, held-out test AUC 0.87–0.97.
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

| Use | Dataset | Local files |
| --- | --- | --- |
| Training | [Defactify / MS COCOAI](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset): real COCO photos vs SD 2.1, SDXL, SD 3, DALL-E 3, Midjourney v6 | `image_data/defactify/train-0000{0,1}.parquet`, `validation-0000{0,1}.parquet` |
| Training | [julienlucas/midjourney-dalle-sd-dataset](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset) (MIT) | `image_data/julienlucas/train-0000{0,1,2}.parquet` |
| Test | Both datasets' held-out test splits | `image_data/defactify/test-00000.parquet`, `image_data/julienlucas/test-00000.parquet` |
| Test (unseen generators) | [Robo531/ai-detector-benchmark-test-data](https://huggingface.co/datasets/Robo531/ai-detector-benchmark-test-data) (Apache-2.0): FLUX, SDXL, Nano Banana Pro, SeeDream, ImageGBT vs varied real images | `image_data/benchmark/*.parquet` (never used for training) |

Each file is the matching `data/...parquet` shard from the dataset page, renamed as shown.

```powershell
python train_image_classifier.py                 # CLIP ViT-B/32 (default)
python train_image_classifier.py --backbone mobilenetv2
python export_image_samples.py   # optional: held-out sample images for the web UI
```

Images are centre-cropped to a square before resizing, because most generators output square images and most photos are not, so squashing them would let the model learn the aspect ratio instead of real AI traces. Each training image is also added as a downscaled, JPEG-recompressed copy, so the model copes with images that were resized and re-saved by social apps. Only the small classifier head is saved (`models/insta_ai_image.keras`); the CLIP backbone is downloaded by KerasHub on first use and cached.

Held-out results (saved in `models/insta_ai_image.metadata.json`):

| Test set | CLIP ViT-B/32 AUC | Balanced accuracy | MobileNetV2 AUC (same data) |
| --- | --- | --- | --- |
| COCOAI test | 0.97 | 92% | 0.83 |
| MJ/DALL-E/SD test | 0.96 | 90% | 0.84 |
| Unseen-generator benchmark (all 700 images) | 0.87 | 79% | 0.68 |

## Limitations

- The video model was trained on 66 videos; expect roughly 75% accuracy on new videos.
- The image model is weakest on generators it never saw (about 76–82% balanced accuracy on the benchmark) and on real images that aren't everyday photos: it flags most drawings and illustrations, and some studio product shots, as AI. About 5% of ordinary real photos are also flagged.
- Scores are screening estimates, not forensic proof.
