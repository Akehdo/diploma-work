# GPU image for dataset preparation, training and evaluation (python -m ml ...).
# PyTorch CUDA wheels bundle the CUDA runtime and cuDNN, so the host only needs
# the NVIDIA driver (>= 570 for CUDA 12.8) and the NVIDIA Container Toolkit.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/cache/torch \
    HOME=/tmp

WORKDIR /workspace/backend

COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements-ml.txt

COPY app ./app
COPY ml ./ml

# Writable for any uid: compose runs the container as the host user so that
# files in data/ and runs/ are not owned by root.
RUN mkdir -p /cache/torch /workspace/data /workspace/runs \
    && chmod 0777 /cache/torch /workspace/data /workspace/runs

ENTRYPOINT ["python", "-m", "ml"]
CMD ["check"]
