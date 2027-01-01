import io
from pathlib import Path
import wave

from fastapi.testclient import TestClient
import pytest

import server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server.model, "load", lambda: None)
    monkeypatch.setattr(server.model, "model", None)
    monkeypatch.setattr(server.model, "error", "missing checkpoint")
    with TestClient(server.app) as test_client:
        yield test_client


def wav_bytes(seconds=0.1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\0\0" * int(seconds * 44100))
    return buffer.getvalue()


def test_missing_model_is_explicit(client):
    assert client.get("/health").json()["ready"] is False
    result = client.post("/api/humming/transcribe", files={"audio": ("sample.wav", wav_bytes(), "audio/wav")})
    assert result.status_code == 503
    assert result.json()["detail"] == "missing checkpoint"


def test_valid_audio_returns_midi_and_cleans_temporary_files(client, monkeypatch):
    monkeypatch.setattr(server.model, "model", object())
    paths = []

    def fake_transcribe(wav, output):
        paths.append(wav)
        with wave.open(str(wav), "rb") as decoded:
            assert decoded.getframerate() == 44100
            assert decoded.getnchannels() == 1
        output.write_bytes(b"MThd-test")

    monkeypatch.setattr(server.model, "transcribe", fake_transcribe)
    result = client.post("/api/humming/transcribe", files={"audio": ("sample.wav", wav_bytes(), "audio/wav")})
    assert result.status_code == 200
    assert result.content == b"MThd-test"
    assert result.headers["content-type"] == "audio/midi"
    assert not Path(paths[0]).exists()


def test_invalid_and_long_audio_are_rejected(client, monkeypatch):
    monkeypatch.setattr(server.model, "model", object())
    bad = client.post("/api/humming/transcribe", files={"audio": ("bad.wav", b"not audio", "audio/wav")})
    assert bad.status_code == 400
    long = client.post("/api/humming/transcribe", files={"audio": ("long.wav", wav_bytes(61), "audio/wav")})
    assert long.status_code == 413
