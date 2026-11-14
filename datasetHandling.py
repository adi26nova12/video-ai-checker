import os
from pathlib import Path

data_path = Path("dataset/")

def walk_through_dir(video_path):
    for dirpath, dirnames, filenames in os.walk(video_path):
        print(f"There are {len(dirnames)} directories and {len(filenames)} videos in {dirpath}")

walk_through_dir(data_path)