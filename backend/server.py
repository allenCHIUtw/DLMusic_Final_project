"""Local API for humming transcription."""
from contextlib import asynccontextmanager
import asyncio
import logging
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from humtrans import HumTrans, ModelUnavailable
from pipeline_api import create_router
from hum2edit.domain import ModelSpec
from hum2edit.runtime import build_runtime

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 60
model = HumTrans()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(model.load)
    yield


app = FastAPI(title="Hum2Edit transcription", lifespan=lifespan)


@lru_cache(maxsize=1)
def pipeline_runtime():
    return build_runtime(os.environ.get("HUM2EDIT_FACTORY"))


app.include_router(create_router(
    pipeline_runtime,
    Path(os.environ["HUM2EDIT_CHECKPOINT"]).expanduser() if os.environ.get("HUM2EDIT_CHECKPOINT") else None,
    ModelSpec(os.environ.get("HUM2EDIT_REPRESENTATION", "grid16-four-stream-v2"),
              os.environ.get("HUM2EDIT_DECODING", "masked-prediction"),
              os.environ.get("HUM2EDIT_ARCHITECTURE", "v3-ah-bidirectional")),
))


@app.get("/health")
def health():
    return {"mode": "dynamic-humtrans", "model": model.model_name, "ready": model.model is not None, "detail": model.error}


@app.post("/api/humming/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    if model.model is None:
        raise HTTPException(status_code=503, detail=model.error)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hum2edit-") as folder:
        folder_path = Path(folder)
        source, wav, midi = folder_path / "input", folder_path / "audio.wav", folder_path / "result.mid"
        size = 0
        try:
            with source.open("wb") as dest:
                while chunk := await audio.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(status_code=413, detail="音訊檔案不能超過 25 MB")
                    dest.write(chunk)
        finally:
            await audio.close()
        if not size:
            raise HTTPException(status_code=400, detail="音訊檔案是空的")
        try:
            result = await asyncio.to_thread(subprocess.run,
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", "-y", str(wav)],
                capture_output=True, timeout=30, check=False)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            raise HTTPException(status_code=503, detail="音訊解碼器無法使用或逾時")
        if result.returncode:
            raise HTTPException(status_code=400, detail="無法解碼此音訊檔案")
        try:
            with wave.open(str(wav), "rb") as decoded:
                duration = decoded.getnframes() / decoded.getframerate()
        except (wave.Error, ZeroDivisionError):
            raise HTTPException(status_code=400, detail="無法讀取轉換後的音訊")
        if duration <= 0:
            raise HTTPException(status_code=400, detail="音訊是空的")
        if duration > MAX_SECONDS:
            raise HTTPException(status_code=413, detail=f"音訊不能超過 {MAX_SECONDS} 秒")
        try:
            await asyncio.to_thread(model.transcribe, wav, midi)
        except ModelUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            logging.exception("Dynamic HumTrans inference failed")
            raise HTTPException(status_code=500, detail="模型推論失敗，請查看後端紀錄")
        return Response(content=midi.read_bytes(), media_type="audio/midi", headers={"X-Processing-Ms": str(round((time.monotonic()-started)*1000)), "X-Humtrans-Model": model.model_name})
