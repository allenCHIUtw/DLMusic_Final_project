"""HTTP adapter for the same inference workflow used by the CLI."""
import asyncio
import logging
import json
from pathlib import Path
import tempfile
from typing import Callable

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from hum2edit.domain import BarRange, InferenceRequest, ModelSpec, ModulesUnavailable, PipelineError
from hum2edit.runtime import Runtime
from hum2edit.workflows import InferencePipeline

MAX_MIDI_BYTES = 10 * 1024 * 1024


async def save_upload(upload: UploadFile, path: Path) -> None:
    size = 0
    with path.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_MIDI_BYTES:
                raise HTTPException(413, "MIDI 檔案不能超過 10 MB")
            output.write(chunk)
    if size == 0:
        raise HTTPException(400, "MIDI 檔案是空的")
    with path.open("rb") as source:
        if source.read(4) != b"MThd":
            raise HTTPException(400, "請提供有效的 MIDI 檔案")


def create_router(provider: Callable[[], Runtime], checkpoint: Path | None,
                  spec: ModelSpec = ModelSpec()) -> APIRouter:
    router = APIRouter()
    # Concrete GPU adapters need not be thread-safe. Serialize requests per worker.
    generation_lock = asyncio.Lock()

    @router.get("/api/pipeline/status")
    def status():
        missing = provider().missing("infer")
        return {"configured": not missing and checkpoint is not None and checkpoint.is_file(),
                "missing_modules": missing, "checkpoint_configured": checkpoint is not None and checkpoint.is_file(),
                "representation": spec.representation, "decoding": spec.decoding,
                "architecture": spec.architecture}

    @router.post("/api/generate")
    async def generate(source_midi: UploadFile = File(...), humming_midi: UploadFile = File(...),
                       start_bar: int = Form(...), end_bar: int = Form(...), seed: int = Form(0)):
        try:
            bars = BarRange(start_bar, end_bar)
            runtime = provider()
            runtime.require("infer")
            if checkpoint is None or not checkpoint.is_file():
                raise HTTPException(503, {"code": "checkpoint_unavailable", "message": "尚未設定生成模型權重"})
            with tempfile.TemporaryDirectory(prefix="hum2edit-generation-") as folder:
                root = Path(folder)
                source, humming, output = root / "source.mid", root / "humming.mid", root / "result.mid"
                await save_upload(source_midi, source)
                await save_upload(humming_midi, humming)
                request = InferenceRequest(source, humming, output, bars, checkpoint, seed=seed, spec=spec)
                async with generation_lock:
                    # Keep temporary files alive until the worker finishes, including client cancellation.
                    task = asyncio.create_task(asyncio.to_thread(InferencePipeline(runtime).run, request))
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        await task
                        raise
                headers = {}
                report_path = output.with_suffix('.mid.report.json')
                if report_path.is_file():
                    audit = json.loads(report_path.read_text())
                    headers = {'X-Hum2Edit-Boundary-Policy': audit['merge']['boundary_policy'],
                               'X-Hum2Edit-Affected-Notes': str(audit['merge']['affected_source_note_count'])}
                return Response(output.read_bytes(), media_type="audio/midi", headers=headers)
        except ModulesUnavailable as exc:
            raise HTTPException(503, {"code": "modules_unavailable", "message": "生成管線尚未完成",
                                      "missing_modules": exc.modules}) from exc
        except (PipelineError, ValueError) as exc:
            raise HTTPException(422, {"code": "invalid_generation", "message": str(exc)}) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logging.exception("Generation pipeline failed")
            raise HTTPException(500, "生成失敗，請查看後端紀錄") from exc
        finally:
            await source_midi.close()
            await humming_midi.close()

    return router
