# Use PyTorch base image with CUDA support
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    git \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Madmom from source (to fix build issues)
RUN pip install Cython numpy
RUN pip install --no-build-isolation git+https://github.com/CPJKU/madmom.git

# Install Python dependencies (filtering out madmom/demucs to avoid conflicts)
COPY requirements.txt .
RUN grep -v "madmom" requirements.txt | grep -v "demucs" > requirements_temp.txt && \
    pip install --no-cache-dir -r requirements_temp.txt && \
    rm requirements_temp.txt

# Install patched Demucs from local source
COPY demucs_source ./demucs_source
RUN pip install -e ./demucs_source

# Copy source code
COPY . .

# Run builder script to cache models (if implemented)
RUN python builder.py

# Set entrypoint
CMD [ "python", "-u", "handler.py" ]
