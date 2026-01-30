FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . /app

# Install Python dependencies
RUN pip install --no-cache-dir -e .[paraformer-local,edge-tts,server]

# Expose the port
EXPOSE 11995

# Entry point
ENTRYPOINT ["python", "examples/sample_app/configurable_server.py"]
CMD ["--config", "config/mosiagent_config_0.json", "--port", "11995"]




