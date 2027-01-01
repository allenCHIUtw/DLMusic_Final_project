from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from pipeline_api import create_router
from hum2edit.runtime import Runtime
from test_workflows import Substitutes


def client_for(runtime, checkpoint=None):
    app = FastAPI()
    app.include_router(create_router(lambda: runtime, checkpoint))
    return TestClient(app)


def files():
    return {"source_midi": ("source.mid", b"MThd-fixture", "audio/midi"),
            "humming_midi": ("hum.mid", b"MThd-fixture", "audio/midi")}


def test_unimplemented_modules_have_explicit_status_and_503():
    with client_for(Runtime()) as client:
        assert client.get("/api/pipeline/status").json()["configured"] is False
        response = client.post("/api/generate", data={"start_bar": 1, "end_bar": 2}, files=files())
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "modules_unavailable"


def test_api_uses_inference_workflow_and_cleans_uploaded_files(tmp_path):
    adapters = Substitutes()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    paths = []
    original_read = adapters.read

    def read(path):
        paths.append(path)
        return original_read(path)

    adapters.read = read
    with client_for(adapters.runtime(), checkpoint) as client:
        response = client.post("/api/generate", data={"start_bar": 1, "end_bar": 2}, files=files())
        assert response.status_code == 200 and response.content == b"MThd-substitute"
    assert paths and not any(path.exists() for path in paths)
    assert adapters.calls.count("integrity") == 2


@pytest.mark.parametrize("start,end", [(2, 2), (-1, 2), (3, 2)])
def test_invalid_bar_ranges_are_rejected(start, end):
    with client_for(Runtime()) as client:
        response = client.post("/api/generate", data={"start_bar": start, "end_bar": end}, files=files())
        assert response.status_code == 422
