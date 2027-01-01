"""Local transcription routes copied from backend/server.py for the temporary app."""
import asyncio
import logging
from pathlib import Path
import subprocess
import tempfile
import time
import wave

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from .humtrans import ModelUnavailable

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 60


async def finish_worker(function, *args, **kwargs):
    """Keep temporary files alive until the worker exits, even if the client leaves."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def create_router(model, generation_ready):
    router = APIRouter()
    lock = asyncio.Lock()

    @router.get('/health')
    def health():
        return {'mode': 'dynamic-humtrans', 'model': model.model_name,
                'ready': model.model is not None, 'detail': model.error,
                'generation_ready': generation_ready(), 'generation_model': 'V5A3'}

    @router.post('/api/humming/transcribe')
    async def transcribe(audio: UploadFile = File(...)):
        started = time.monotonic()
        try:
            if model.model is None:
                raise HTTPException(503, model.error)
            with tempfile.TemporaryDirectory(prefix='hum2edit-v5a3-transcription-') as folder:
                root = Path(folder)
                source, wav, midi = root / 'input', root / 'audio.wav', root / 'result.mid'
                size = 0
                with source.open('wb') as output:
                    while chunk := await audio.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise HTTPException(413, '音訊檔案不能超過 25 MB')
                        output.write(chunk)
                if not size:
                    raise HTTPException(400, '音訊檔案是空的')
                # Decode/infer serially so concurrent uploads don't multiply model memory.
                async with lock:
                    try:
                        result = await finish_worker(subprocess.run,
                            ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(source),
                             '-t', str(MAX_SECONDS + 1), '-ac', '1', '-ar', '44100',
                             '-c:a', 'pcm_s16le', '-y', str(wav)],
                            capture_output=True, timeout=30, check=False)
                    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
                        raise HTTPException(503, '音訊解碼器無法使用或逾時') from exc
                    if result.returncode:
                        raise HTTPException(400, '無法解碼此音訊檔案')
                    try:
                        with wave.open(str(wav), 'rb') as decoded:
                            duration = decoded.getnframes() / decoded.getframerate()
                    except (OSError, EOFError, wave.Error, ZeroDivisionError) as exc:
                        raise HTTPException(400, '無法讀取轉換後的音訊') from exc
                    if duration <= 0:
                        raise HTTPException(400, '音訊是空的')
                    if duration > MAX_SECONDS:
                        raise HTTPException(413, f'音訊不能超過 {MAX_SECONDS} 秒')
                    try:
                        await finish_worker(model.transcribe, wav, midi)
                        content = midi.read_bytes()
                    except ModelUnavailable as exc:
                        raise HTTPException(503, str(exc)) from exc
                    except ValueError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    except Exception as exc:
                        logging.exception('Temporary HumTrans inference failed')
                        raise HTTPException(500, '模型推論失敗，請查看後端紀錄') from exc
                return Response(content, media_type='audio/midi', headers={
                    'X-Processing-Ms': str(round((time.monotonic() - started) * 1000)),
                    'X-Humtrans-Model': model.model_name,
                })
        finally:
            await audio.close()

    return router
