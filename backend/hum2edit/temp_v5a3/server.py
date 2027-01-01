"""V5A3 generation + HumTrans: python -m hum2edit.temp_v5a3.server."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

try:
    from backend.pipeline_api import save_upload
except ImportError:
    from pipeline_api import save_upload
from hum2edit.domain import PipelineError
from .bridge import V5A3Bridge
from .humtrans import HumTrans
from .transcription import create_router as transcription_router

ROOT = Path(__file__).resolve().parent


def create_app(checkpoint=None, device=None, temperature=0.2, rounds=10, *, transcriber=None):
    checkpoint = Path(checkpoint or os.environ.get('V5A3_CHECKPOINT', ROOT / 'v5a3_cl_best.pt'))
    device = device or os.environ.get('V5A3_DEVICE', 'cpu')
    transcriber = transcriber if transcriber is not None else HumTrans()

    @asynccontextmanager
    async def lifespan(app):
        app.state.bridge = await asyncio.to_thread(V5A3Bridge, checkpoint, device, temperature, rounds)
        await asyncio.to_thread(transcriber.load)
        if transcriber.model is None:
            logging.warning('Transcription unavailable: %s', transcriber.error)
        yield

    app = FastAPI(title='Hum2Edit temporary V5A3 + transcription (no chords)', lifespan=lifespan)
    app.state.bridge = None
    app.state.transcriber = transcriber
    app.include_router(transcription_router(transcriber, lambda: app.state.bridge is not None))
    lock = asyncio.Lock()

    @app.get('/api/pipeline/status')
    def status():
        bridge = app.state.bridge
        return {'configured': bridge is not None, 'ready': bridge is not None,
                'missing_modules': [] if bridge is not None else ['v5a3_model'],
                'checkpoint_configured': checkpoint.is_file(),
                'representation': 'v5a3-four-stream', 'decoding': 'maskgit' if rounds else 'left-to-right',
                'architecture': 'V5A3', 'chord_on': False, 'chords_supported': True,
                'transcription_ready': transcriber.model is not None,
                'transcription_model': transcriber.model_name,
                'transcription_detail': transcriber.error,
                'device': bridge.device if bridge else device,
                'trained_mask_bars': bridge.ck.get('mask_bars', []) if bridge else []}

    @app.post('/api/generate')
    async def generate(source_midi: UploadFile = File(...), humming_midi: UploadFile = File(...),
                       start_bar: int = Form(...), end_bar: int = Form(...), seed: int = Form(0),
                       chords: str | None = Form(None)):
        try:
            if app.state.bridge is None:
                raise HTTPException(503, 'V5A3 模型尚未載入')
            chords_data = None
            if chords is not None:
                try:
                    chords_data = json.loads(chords)
                except ValueError as exc:
                    raise HTTPException(422, {'code': 'invalid_chords', 'message': 'chords JSON 格式不合法'}) from exc
            with tempfile.TemporaryDirectory(prefix='hum2edit-v5a3-') as folder:
                root = Path(folder)
                source, hum, output = root / 'source.mid', root / 'hum.mid', root / 'result.mid'
                await save_upload(source_midi, source)
                await save_upload(humming_midi, hum)
                async with lock:
                    task = asyncio.create_task(asyncio.to_thread(app.state.bridge.generate,
                        source, hum, output, start_bar, end_bar, seed, chords_data))
                    try:
                        report = await asyncio.shield(task)
                    except asyncio.CancelledError:
                        await task
                        raise
                logging.info('V5A3 generation: %s', json.dumps(report, ensure_ascii=False))
                return Response(output.read_bytes(), media_type='audio/midi', headers={
                    'X-Hum2Edit-Model': 'V5A3',
                    'X-Hum2Edit-Chord-On': 'true' if report['chord_on'] else 'false',
                    'X-Hum2Edit-Boundary-Policy': report['merge']['boundary_policy'],
                    'X-Hum2Edit-Affected-Notes': str(report['merge']['affected_source_note_count']),
                    'X-Hum2Edit-Kstar': str(report['kstar']),
                })
        except (PipelineError, ValueError) as exc:
            raise HTTPException(422, {'code': 'invalid_generation', 'message': str(exc)}) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logging.exception('V5A3 generation failed')
            raise HTTPException(500, 'V5A3 生成失敗，請查看臨時後端紀錄') from exc
        finally:
            await source_midi.close()
            await humming_midi.close()

    return app


if __name__ == '__main__':
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'])
    parser.add_argument('--port', type=int, default=int(os.environ.get('V5A3_PORT', '8010')))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--rounds', type=int, default=10)
    args = parser.parse_args()
    uvicorn.run(create_app(args.checkpoint, args.device, args.temperature, args.rounds),
                host=args.host, port=args.port)
