"""Composition root. Empty slots are intentional, never fake model implementations."""
from dataclasses import dataclass
from importlib import import_module

from . import ports
from .domain import ModulesUnavailable, PipelineError
from .training import DiagramBatchBuilder


@dataclass
class Runtime:
    midi: ports.MidiIO | None = None
    context_builder: ports.ContextBuilder | None = None
    humming_transcriber: ports.HummingTranscriber | None = None
    humming_aligner: ports.HummingAligner | None = None
    tokenizer: ports.Tokenizer | None = None
    model: ports.ConditionalInfillingModel | None = None
    midi_merger: ports.MidiMerger | None = None
    integrity: ports.IntegrityValidator | None = None
    data: ports.DataModule | None = None
    melody_extractor: ports.MelodyExtractor | None = None
    humming_condition_builder: ports.HummingConditionBuilder | None = None
    midi_augmenter: ports.MidiAugmenter | None = None
    batch_builder: ports.TrainingBatchBuilder | None = None
    loss_composer: ports.LossComposer | None = None
    trainer: ports.TrainingEngine | None = None
    checkpoints: ports.Checkpoints | None = None
    evaluator: ports.Evaluator | None = None

    def __post_init__(self) -> None:
        self.assemble()

    def assemble(self) -> None:
        """Wire the standard training builder when its concrete dependencies exist.

        Keep a factory-supplied custom builder. Missing numerical adapters remain
        unavailable; never create substitutes for production use.
        """
        if self.batch_builder is None and all(component is not None for component in (
                self.melody_extractor, self.humming_condition_builder, self.tokenizer)):
            self.batch_builder = DiagramBatchBuilder(
                melody_extractor=self.melody_extractor,
                humming_condition_builder=self.humming_condition_builder,
                tokenizer=self.tokenizer,
                midi_augmenter=self.midi_augmenter,
            )

    def missing(self, workflow: str, *, audio: bool = False) -> list[str]:
        requirements = {
            "prepare": ("data",),
            "inspect-batch": ("data", "batch_builder"),
            "train": ("data", "batch_builder", "model", "loss_composer", "trainer", "checkpoints"),
            "evaluate": ("data", "batch_builder", "model", "evaluator"),
            "infer": ("midi", "context_builder", "humming_aligner", "tokenizer", "model", "midi_merger", "integrity"),
        }
        needed = requirements[workflow] + (("humming_transcriber",) if audio and workflow == "infer" else ())
        return [name for name in needed if getattr(self, name) is None]

    def require(self, workflow: str, *, audio: bool = False) -> None:
        # Also support factories that populate adapters after Runtime().
        self.assemble()
        if missing := self.missing(workflow, audio=audio):
            raise ModulesUnavailable(missing)


def build_runtime(factory: str | None = None) -> Runtime:
    """An optional trusted local module:function returns configured adapters."""
    if factory is None:
        return Runtime()
    module, separator, name = factory.partition(":")
    if not separator or not module or not name:
        raise PipelineError("Factory must use module:function syntax")
    runtime = getattr(import_module(module), name)()
    if not isinstance(runtime, Runtime):
        raise PipelineError("Factory must return hum2edit.runtime.Runtime")
    runtime.assemble()
    return runtime

