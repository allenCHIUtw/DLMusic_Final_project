"""Concrete MIDI inference and optional torch training runtime; audio remains separate."""
from hum2edit.runtime import Runtime
from .context import BeatContextBuilder, TrackMelodyExtractor
from .datasets import Pop909DataModule
from .midi import MidoMidiIO
from .humming import JointMidiAugmenter, ParametricHummingBuilder
from .tokenizer import GridTokenizer
from .inference import InferenceContextBuilder, LocalBeatHummingAligner
from .merging import LocalMidiMerger, LocalIntegrityValidator


def build_runtime(data_module_class=Pop909DataModule):
    midi=MidoMidiIO(note_overlap="fifo", global_conflicts="last")
    context=BeatContextBuilder()
    runtime = Runtime(midi=midi,context_builder=InferenceContextBuilder(),
                   melody_extractor=TrackMelodyExtractor(),data=data_module_class(midi,context),
                   tokenizer=GridTokenizer(), midi_augmenter=JointMidiAugmenter(),
                   humming_condition_builder=ParametricHummingBuilder(),
                   humming_aligner=LocalBeatHummingAligner(), midi_merger=LocalMidiMerger(),
                   integrity=LocalIntegrityValidator(midi))
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != 'torch':
            raise
        return runtime
    from .model import TorchInfillingModel
    from .losses import Pop909Loss
    from .engine import TorchTrainingEngine
    from .checkpoints import TorchCheckpoints
    from .evaluation import TorchEvaluator
    runtime.model = TorchInfillingModel()
    runtime.loss_composer = Pop909Loss()
    runtime.trainer = TorchTrainingEngine(runtime.data, runtime.batch_builder)
    runtime.checkpoints = TorchCheckpoints()
    runtime.evaluator = TorchEvaluator(lambda: getattr(runtime.data, 'config', None))
    return runtime


def build_cl_runtime():
    """Use corrected POP909-CL timing with the shared training adapters."""
    from .datasets_cl import Pop909CLDataModule
    return build_runtime(data_module_class=Pop909CLDataModule)
