import os
import tempfile
import time

import torch
from fastapi import FastAPI, File, UploadFile
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)

MODEL_NAME = "shyngys879/kazakh-whisper-large-v3-turbo"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TORCH_DTYPE = (
    torch.float16
    if torch.cuda.is_available()
    else torch.float32
)

print(f"Loading model: {MODEL_NAME}")

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_NAME,
    dtype=TORCH_DTYPE,
    low_cpu_mem_usage=True,
    use_safetensors=True,
)

model.to(DEVICE)

processor = AutoProcessor.from_pretrained(MODEL_NAME)

asr = pipeline(
    task="automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=TORCH_DTYPE,
    device=0 if torch.cuda.is_available() else -1,
)

print("Model loaded")

app = FastAPI(
    title="Kazakh Whisper API",
    version="1.0",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "cuda": torch.cuda.is_available(),
        "device": DEVICE,
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    ) as tmp:
        tmp.write(await file.read())
        filename = tmp.name

    start = time.time()

    try:

        result = asr(
            filename,
            return_timestamps=True,
            generate_kwargs={
                "language": "kk",
                "task": "transcribe",
            },
        )

    finally:
        os.unlink(filename)

    elapsed = round(time.time() - start, 3)

    segments = []

    for chunk in result.get("chunks", []):
        ts = chunk.get("timestamp", (None, None))

        segments.append(
            {
                "start": ts[0],
                "end": ts[1],
                "text": chunk["text"].strip(),
            }
        )

    return {
        "text": result["text"].strip(),
        "segments": segments,
        "model": MODEL_NAME,
        "processing_time_sec": elapsed,
    }
