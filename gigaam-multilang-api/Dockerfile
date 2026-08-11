FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime

RUN apt-get update && \
    apt-get install -y ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

RUN pip install --no-cache-dir --break-system-packages --force-reinstall \
        torchcodec --index-url https://download.pytorch.org/whl/cu126

COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

