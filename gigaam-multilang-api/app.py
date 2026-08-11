import os
import tempfile
import time

import torch

# --- фикс для pyannote/segmentation-3.0 под PyTorch 2.6+ ---
# С версии 2.6 torch.load по умолчанию использует weights_only=True,
# а чекпоинт pyannote содержит объекты, не входящие в safe-list.
# lightning вызывает torch.load с явным weights_only=True, поэтому
# перезаписываем kwarg напрямую, а не через setdefault.
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load
# --- конец фикса ---

from fastapi import FastAPI, UploadFile, File
from transformers import AutoModel

MODEL_NAME = "ai-sage/GigaAM-Multilingual"

# Доступные варианты: ssl, ctc, large_ssl, large_ctc.
# У Multilingual нет e2e_ctc/e2e_rnnt как у v3 — на выходе CTC-декодера
# ожидайте текст без пунктуации и в нижнем регистре.
# large_ctc (600M) точнее, но требует больше VRAM и времени; ctc (220M) быстрее.
REVISION = os.environ.get("GIGAAM_REVISION", "ctc")

app = FastAPI(
    title="GigaAM-Multilingual ASR API",
    version="1.0"
)

print(f"Loading model (revision={REVISION})...")

model = AutoModel.from_pretrained(
    MODEL_NAME,
    revision=REVISION,
    trust_remote_code=True,
)

if torch.cuda.is_available():
    model = model.cuda()

model.eval()

print("Model loaded")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "revision": REVISION,
        "cuda": torch.cuda.is_available()
    }


def _segment_text(seg):
    """Достаёт текст сегмента независимо от версии GigaAM."""

    if isinstance(seg, dict):
        if "text" in seg:
            return seg["text"]

        if "transcription" in seg:
            return seg["transcription"]

        raise KeyError(
            f"Unknown dict segment format, keys: {list(seg.keys())}"
        )

    if isinstance(seg, str):
        return seg

    # GigaAM Multilingual / modeling_gigaam.Segment
    if hasattr(seg, "text"):
        return seg.text

    raise TypeError(
        f"Unknown segment type: {type(seg)}, attrs={dir(seg)}"
    )

@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...)
):

    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as tmp:

        data = await file.read()
        tmp.write(data)

        filename = tmp.name

    start = time.time()

    try:
        result = model.transcribe_longform(filename)

        text = " ".join(_segment_text(seg) for seg in result).strip()
        segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            }
            for seg in result
        ]
        segments = result

    finally:
        os.unlink(filename)

    elapsed = time.time() - start

    return {
        "text": text,
        "segments": segments,
        "model": MODEL_NAME,
        "revision": REVISION,
        "processing_time_sec": round(elapsed, 3)
    }
