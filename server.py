import json
import mimetypes
import os
import tempfile
import urllib.parse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "videos"
IMAGE_SAMPLES_DIR = ROOT / "image_data" / "samples"
SAMPLE_DIRS = (VIDEOS_DIR, IMAGE_SAMPLES_DIR)
MODEL_PATH = ROOT / "models" / "insta_ai_mobilenetv2.keras"
IMAGE_MODEL_PATH = ROOT / "models" / "insta_ai_image.keras"
METADATA_PATH = MODEL_PATH.with_suffix(".metadata.json")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def is_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in IMAGE_EXTS


def predict_file(path: Path, display_name: str):
    """Route to the image or video model based on the file extension."""
    suffix = Path(display_name).suffix.lower()
    if suffix not in IMAGE_EXTS | VIDEO_EXTS:
        raise ValueError(
            f"Unsupported file type '{suffix or display_name}'. Use a video "
            f"({', '.join(sorted(VIDEO_EXTS))}) or an image ({', '.join(sorted(IMAGE_EXTS))})."
        )
    image = is_image(display_name)
    if image and not IMAGE_MODEL_PATH.exists():
        raise ValueError("Image model not found. Train it with: python train_image_classifier.py")

    # Errors from the decoders mention the temp file path; replace them with a friendly message.
    try:
        if image:
            from predict_image import get_model as get_image_model
            from predict_image import predict_image

            result = predict_image(path, model=get_image_model(IMAGE_MODEL_PATH))
        else:
            from predict_video import predict_video

            result = predict_video(path, model_path=MODEL_PATH, model=get_server_model())
            result["media_type"] = "video"
    except (OSError, RuntimeError) as error:
        kind = "image" if image else "video"
        raise ValueError(f"Could not read '{display_name}' as {'an' if image else 'a'} {kind} file.") from error
    result["file"] = display_name
    result["model"] = model_label(IMAGE_MODEL_PATH if image else MODEL_PATH, "Image" if image else "Video")
    return public_result(result)


BACKBONE_LABELS = {
    "mobilenetv2": "MobileNetV2",
    "clip_vit_base_patch32": "CLIP ViT-B/32",
    "clip_vit_base_patch16": "CLIP ViT-B/16",
}


def model_label(model_path: Path, kind: str) -> str:
    """Human-readable model name for the UI, e.g. 'Image model (CLIP ViT-B/32)'."""
    try:
        metadata = json.loads(model_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = {}
    backbone = metadata.get("backbone", "mobilenetv2")
    return f"{kind} model ({BACKBONE_LABELS.get(backbone, backbone)})"


def training_videos():
    """Return the set of videos (relative to videos/, posix style) the current model was trained on."""
    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {name.replace("\\", "/") for name in metadata.get("trained_on_videos", [])}


def public_result(result):
    """Drop fields that expose local filesystem paths."""
    result.pop("path", None)
    return result

# Lazy or pre-cached model reference
_MODEL = None


def get_server_model():
    global _MODEL
    if _MODEL is None and MODEL_PATH.exists():
        from predict_video import get_model
        _MODEL = get_model(MODEL_PATH)
    return _MODEL


class DetectorHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/examples":
            self.handle_get_examples()
            return

        if path == "/api/predict-example":
            self.handle_predict_example(parsed.query)
            return

        if path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/index.html")
            self.end_headers()
            return

        super().do_GET()

    def handle_get_examples(self):
        """Return a curated list of sample test videos from the dataset."""
        examples = [
            {
                "id": "ai_val_12",
                "label": "AI Video (Val #12)",
                "category": "ai",
                "file": "ai (12).mp4",
                "rel_path": "videos/val/ai/ai (12).mp4",
            },
            {
                "id": "ai_val_19",
                "label": "AI Video (Val #19)",
                "category": "ai",
                "file": "ai (19).mp4",
                "rel_path": "videos/val/ai/ai (19).mp4",
            },
            {
                "id": "ai_train_1",
                "label": "AI Video (Train #1)",
                "category": "ai",
                "file": "ai (1).mp4",
                "rel_path": "videos/train/ai/ai (1).mp4",
            },
            {
                "id": "real_val_1",
                "label": "Real Video (Val #1)",
                "category": "real",
                "file": "real (1).mp4",
                "rel_path": "videos/val/real/real (1).mp4",
            },
            {
                "id": "real_val_23",
                "label": "Real Video (Val #23)",
                "category": "real",
                "file": "real (23).mp4",
                "rel_path": "videos/val/real/real (23).mp4",
            },
            {
                "id": "real_train_10",
                "label": "Real Video (Train #10)",
                "category": "real",
                "file": "real (10).mp4",
                "rel_path": "videos/train/real/real (10).mp4",
            },
        ]
        # Only include examples that actually exist on disk, and flag ones the model was trained on
        trained = training_videos()
        available = []
        for e in examples:
            if (ROOT / e["rel_path"]).exists():
                e["in_training"] = e["rel_path"].removeprefix("videos/") in trained
                e["media_type"] = "video"
                available.append(e)

        # Held-out test images exported by export_image_samples.py (never used for training)
        manifest = IMAGE_SAMPLES_DIR / "samples.json"
        if manifest.exists() and IMAGE_MODEL_PATH.exists():
            for e in json.loads(manifest.read_text(encoding="utf-8")):
                if (ROOT / e["rel_path"]).exists():
                    available.append({**e, "in_training": False, "media_type": "image"})
        self.send_json({"examples": available})

    def handle_predict_example(self, query_string):
        """Run prediction on a pre-existing sample video on disk."""
        params = urllib.parse.parse_qs(query_string)
        rel_path = params.get("path", [""])[0]
        if not rel_path:
            self.send_json({"error": "Missing 'path' parameter"}, status=HTTPStatus.BAD_REQUEST)
            return

        target_file = (ROOT / rel_path).resolve()
        # Only allow files inside the sample folders (blocks ../ traversal and sibling folders)
        if not any(target_file.is_relative_to(d.resolve()) for d in SAMPLE_DIRS):
            self.send_json({"error": "Invalid file path"}, status=HTTPStatus.FORBIDDEN)
            return

        if not target_file.is_file():
            self.send_json({"error": f"File not found: {rel_path}"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            self.send_json(predict_file(target_file, target_file.name))
        except Exception as error:
            self.send_json({"error": str(error)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            video_bytes, filename = self.read_uploaded_video()
            suffix = Path(filename).suffix or ".mp4"
            # System temp dir, not ROOT: ROOT is served as static files.
            with tempfile.NamedTemporaryFile(
                prefix="upload_",
                suffix=suffix,
                delete=False,
            ) as uploaded:
                uploaded.write(video_bytes)
                upload_path = Path(uploaded.name)

            try:
                result = predict_file(upload_path, filename)
                result["original_filename"] = filename
            finally:
                upload_path.unlink(missing_ok=True)

            self.send_json(result)
        except Exception as error:
            self.send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)

    def read_uploaded_video(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("No video was uploaded.")
        if content_length > MAX_UPLOAD_BYTES:
            raise ValueError("File is too large. Use a file under 200 MB.")

        content_type = self.headers.get("Content-Type", "")
        boundary_marker = "boundary="
        if boundary_marker not in content_type:
            raise ValueError("Expected multipart video upload.")

        boundary = content_type.split(boundary_marker, 1)[1].strip().strip('"').encode()
        body = self.rfile.read(content_length)
        parts = body.split(b"--" + boundary)

        for part in parts:
            header, _, data = part.partition(b"\r\n\r\n")
            # Accept the upload under "file" or the older "video" field name
            if b'name="file"' not in header and b'name="video"' not in header:
                continue

            if not data:
                continue

            filename = self.extract_filename(header.decode("utf-8", errors="ignore"))
            if data.endswith(b"\r\n"):
                data = data[:-2]
            return data, filename

        raise ValueError("Upload field 'file' was not found.")

    @staticmethod
    def extract_filename(header):
        for line in header.splitlines():
            if "filename=" in line:
                for chunk in line.split(";"):
                    chunk = chunk.strip()
                    if chunk.startswith("filename="):
                        val = chunk.split("=", 1)[1].strip().strip('"')
                        return Path(val).name or "upload.mp4"
        return "upload.mp4"

    def send_json(self, payload, status=HTTPStatus.OK):
        response = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def main():
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("video/mp4", ".mp4")
    mimetypes.add_type("video/webm", ".webm")
    mimetypes.add_type("video/quicktime", ".mov")

    print("Pre-loading models for instant inference...")
    try:
        get_server_model()
        print("Video model loaded.")
    except Exception as err:
        print(f"Note: video model will load on first inference ({err})")
    if IMAGE_MODEL_PATH.exists():
        try:
            from predict_image import get_model as get_image_model

            get_image_model(IMAGE_MODEL_PATH)
            print("Image model loaded.")
        except Exception as err:
            print(f"Note: image model will load on first inference ({err})")
    else:
        print("Image model not found; image uploads are disabled until you run train_image_classifier.py.")

    # Local default is 127.0.0.1:8765; hosting (e.g. the Docker image) sets HOST=0.0.0.0 and PORT.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer((host, port), DetectorHandler)
    print(f"Serving Truth Lens at http://{host}:{port}/index.html")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
