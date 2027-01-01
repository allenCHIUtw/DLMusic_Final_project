"""Adapter for an independently installed official Dynamic HumTrans checkout."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
import threading


class ModelUnavailable(RuntimeError):
    pass


class HumTrans:
    def __init__(self) -> None:
        self.model = None
        self.error = "尚未設定 Dynamic HumTrans 模型"
        self.device = None
        self.lock = threading.Lock()
        self.model_name = os.environ.get("HUMTRANS_MODEL", "harmonic_cqt")

    def load(self) -> None:
        upstream = Path(os.environ.get("HUMTRANS_SOURCE", "backend/vendor/humming_transcription")).resolve()
        if self.model_name not in ("cqt_1d", "harmonic_cqt"):
            self.error = "HUMTRANS_MODEL 必須是 cqt_1d 或 harmonic_cqt"
            return
        default_checkpoint = (upstream / "cqt_1d.pt" if self.model_name == "cqt_1d"
                              else upstream / "harmonic_cqt.pt")
        checkpoint = Path(os.environ.get("HUMTRANS_CHECKPOINT", str(default_checkpoint))).resolve()
        if not (upstream / "model.py").is_file():
            self.error = "找不到 Dynamic HumTrans 官方程式；請設定 HUMTRANS_SOURCE"
            return
        if not checkpoint.is_file():
            self.error = f"找不到 {self.model_name} 模型權重；請設定 HUMTRANS_CHECKPOINT"
            return
        try:
            sys.path.insert(0, str(upstream))
            import torch

            model_module = importlib.import_module("model")
            self.eval_module = importlib.import_module("eval")
            self.wav_module = importlib.import_module("wav_to_midi")
            self.librosa = importlib.import_module("librosa")
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Only accept state-dict style checkpoints, never arbitrary pickle objects.
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = (model_module.CQTConv1D(num_classes=90) if self.model_name == "cqt_1d"
                     else model_module.HarmonicCQTConv2D(num_classes=90))
            model.load_state_dict(weights["model_state_dict"], strict=True)
            self.model = model.to(self.device).eval()
            self.error = ""
        except Exception as exc:
            self.error = f"模型載入失敗：{type(exc).__name__}: {exc}"
            self.model = None

    def transcribe(self, wav: Path, output: Path) -> None:
        if self.model is None:
            raise ModelUnavailable(self.error)
        with self.lock, self.torch.inference_mode():
            audio, _ = self.librosa.load(wav, sr=44100, mono=True)
            intervals, _pitches, notes = self.eval_module.extract_intervals_and_pitches_from_model(
                {"wav_data": audio}, self.model, self.device, 89
            )
            if len(notes) == 0:
                raise ValueError("未偵測到音符，請重新錄製或確認音訊有聲音")
            self.wav_module.create_midi_file(intervals, notes, str(output))
