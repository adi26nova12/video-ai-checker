"""Upload Truth Lens to a Hugging Face Space so it gets a public link.

One-time setup: create a free account at https://huggingface.co, then run
    hf auth login
and paste a token with "write" access (Settings -> Access Tokens).

Deploy (creates the Space on the first run, updates it after that):
    python deploy_space.py <your-hf-username>/truth-lens

The Space builds the Dockerfile and serves the app at
https://huggingface.co/spaces/<your-hf-username>/truth-lens
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent

# Same selection as .dockerignore: code, models and a few sample files.
ALLOW = [
    "Dockerfile",
    "README.md",
    "requirements.txt",
    "*.py",
    "index.html",
    "script.js",
    "styles.css",
    "models/*.keras",
    "models/*.json",
    "image_data/samples/*",
    "videos/val/ai/ai (12).mp4",
    "videos/val/ai/ai (19).mp4",
    "videos/val/real/real (23).mp4",
]
IGNORE = ["deploy_space.py", "train_*.py", "datasetHandling.py", "extract_frames.py", "export_image_samples.py"]


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python deploy_space.py <hf-username>/<space-name>")
    repo_id = sys.argv[1]
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=ROOT,
        repo_id=repo_id,
        repo_type="space",
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
        commit_message="Deploy Truth Lens",
    )
    print(f"Uploaded. Build progress and the app: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
