# Container for hosting Truth Lens (used by Hugging Face Spaces, works with any Docker host).
FROM python:3.13-slim

# OpenCV needs these shared libraries at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HOST=0.0.0.0 \
    PORT=7860 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the CLIP weights at build time so the first request is fast
RUN python -c "import keras_hub; keras_hub.models.CLIPBackbone.from_preset('clip_vit_base_patch32')"

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "server.py"]
