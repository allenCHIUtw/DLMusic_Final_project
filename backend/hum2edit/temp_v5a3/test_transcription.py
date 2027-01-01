"""Copied transcription behavior inside the combined temporary server."""
import asyncio
from io import BytesIO
import threading
from types import SimpleNamespace
import wave

from fastapi.testclient import TestClient
import mido
import pytest

from hum2edit.temp_v5a3 import server, transcription
from hum2edit.temp_v5a3.humtrans import ModelUnavailable


def audio_bytes(seconds=0.1):
    buffer = BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(b'\0\0\0\0' * int(seconds * 22050))
    return buffer.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, 'V5A3Bridge', lambda *a: SimpleNamespace(device='cpu', ck={}))
    model = SimpleNamespace(model=None, error='missing checkpoint', model_name='harmonic_cqt', load=lambda: None)
    app = server.create_app(transcriber=model)
    with TestClient(app) as client:
        yield client, model


def test_unavailable_transcriber_does_not_hide_generation(client):
    client, _ = client
    health = client.get('/health').json()
    assert health['ready'] is False and health['generation_ready'] is True
    status = client.get('/api/pipeline/status').json()
    assert status['configured'] is True and status['transcription_ready'] is False
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes())})
    assert response.status_code == 503 and response.json()['detail'] == 'missing checkpoint'


def test_real_ffmpeg_and_cleanup(client):
    client, model = client
    model.model, model.error = object(), ''
    paths = []

    def transcribe(wav, output):
        paths.extend([wav, output])
        with wave.open(str(wav), 'rb') as decoded:
            assert decoded.getnchannels() == 1 and decoded.getframerate() == 44100
        mid = mido.MidiFile()
        track = mido.MidiTrack()
        track.append(mido.Message('note_on', note=60, velocity=90))
        track.append(mido.Message('note_off', note=60, time=480))
        mid.tracks.append(track)
        mid.save(output)

    model.transcribe = transcribe
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes())})
    assert response.status_code == 200
    assert response.headers['content-type'] == 'audio/midi'
    assert response.headers['x-humtrans-model'] == 'harmonic_cqt'
    assert int(response.headers['x-processing-ms']) >= 0
    assert len(mido.MidiFile(file=BytesIO(response.content)).tracks) == 1
    assert all(not p.exists() for p in paths)
    assert client.get('/health').json()['ready'] is True


def test_invalid_empty_long_and_large_audio(client, monkeypatch):
    client, model = client
    model.model = object()
    for data in [b'', b'not an audio file']:
        assert client.post('/api/humming/transcribe', files={'audio': ('h.wav', data)}).status_code == 400
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes(61))})
    assert response.status_code == 413
    monkeypatch.setattr(transcription, 'MAX_BYTES', 10)
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes())})
    assert response.status_code == 413


@pytest.mark.parametrize('exception,status', [(ValueError('no notes'), 422),
    (ModelUnavailable('model missing'), 503), (RuntimeError('inference failed'), 500)])
def test_inference_errors(client, exception, status):
    client, model = client
    model.model = object()

    def fail(*args):
        raise exception

    model.transcribe = fail
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes())})
    assert response.status_code == status


def test_missing_decoder(client, monkeypatch):
    client, model = client
    model.model = object()

    def fail(*args, **kwargs):
        raise FileNotFoundError('ffmpeg')

    monkeypatch.setattr(transcription.subprocess, 'run', fail)
    response = client.post('/api/humming/transcribe', files={'audio': ('h.wav', audio_bytes())})
    assert response.status_code == 503


def test_worker_waits_on_cancellation():
    started, finished = threading.Event(), threading.Event()

    def worker():
        started.set()
        assert finished.wait(timeout=5)

    async def run():
        task = asyncio.create_task(transcription.finish_worker(worker))
        await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        finished.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
