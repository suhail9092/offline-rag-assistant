# Use a Python base image with build tools for llama-cpp
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV TRANSFORMERS_OFFLINE 1
ENV HF_HUB_OFFLINE 1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libopenblas-dev \
    libomp-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install dependencies
# Note: We install llama-cpp-python with CPU focus as standard default
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose ports for Master API (8000), Streamlit (8501), and Worker (8001)
EXPOSE 8000 8501 8001

# Scripts to start different modes will be handled by Docker Compose
# Default to master API
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
