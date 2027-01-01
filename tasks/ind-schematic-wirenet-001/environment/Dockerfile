# VLE solver environment.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    pillow==11.1.0 \
    opencv-python-headless==4.13.0.92 \
    scipy==1.15.2

WORKDIR /workspace
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY assets/ /workspace/

CMD ["sleep", "infinity"]
