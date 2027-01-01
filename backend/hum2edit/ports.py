"""Implement these protocols in adapters; workflows never import torch/librosa/mido."""
from pathlib import Path
from typing import Iterable, Mapping, Protocol

from .domain import (BarRange, Batch, DatasetSplits, Encoded, HummingCondition, Melody, MidiDocument,
                     ModelSpec, MusicContext, Segment, TrainingConfig, TrainingState, TrainingExample)


class MidiIO(Protocol):
    """Quarter-note beat note view plus adapter-owned original event snapshot.

    Raw chord_annotations are not automatically inference conditions.
    """
    def read(self, path: Path) -> MidiDocument: ...
    def write(self, document: MidiDocument, path: Path) -> None: ...


class ContextBuilder(Protocol):
    """Build visible A/C with chord_condition disabled by default.

    Future chord providers may supply explicit user/visible-context conditions;
    never copy hidden-B dataset annotations into an inference condition.
    """
    def build(self, source: MidiDocument, bars: BarRange) -> MusicContext: ...


class HummingTranscriber(Protocol):
    def transcribe(self, audio: Path) -> MidiDocument: ...


class HummingAligner(Protocol):
    def align(self, humming: MidiDocument, context: MusicContext) -> Melody: ...


class Tokenizer(Protocol):
    def encode(self, context: MusicContext, melody: Melody | HummingCondition, spec: ModelSpec) -> Encoded: ...
    def encode_training(self, example: TrainingExample, humming: Melody | HummingCondition, spec: ModelSpec) -> object:
        """Encode A/MASK B/C on a 16th-note grid using the selected representation.

        Keep clean B only as labels; never include its tokens in model inputs.
        Return adapter-owned inputs, separate humming features, padding mask,
        target-position mask and supervision masks. No shifted decoder inputs.
        Chord input comes only from context.chord_condition (default none),
        never implicitly from raw dataset chord_annotations. Chord feature/mask
        encoding remains an adapter responsibility when that path is implemented.
        Only POP909 examples contribute training loss. HumTrans examples are
        evaluation-only; melody labels may be retained for metrics, with absent
        accompaniment labels ignored.
        """
        ...

    def decode(self, generated: Encoded, duration: float) -> Segment: ...


class ConditionalInfillingModel(Protocol):
    """Original bidirectional masked Transformer with humming cross-attention.

    Music self-attention sees visible A/C and remaining masked B in both directions;
    cross-attention reads a separate humming encoder. The PR baseline has four
    stream heads; the piano-roll variant needs state/velocity heads by role/pitch.
    The selected ModelSpec determines the layout; these architectures are not
    interchangeable checkpoints.
    Training and generation share parameters, representation and ModelSpec.
    Tokenizer starts with all B masked. TrainingEngine supervises the complete
    gap without revealing clean target tokens; generation reveals model predictions only.
    No causal decoder is required.
    """
    def forward(self, batch: Batch) -> object:
        """Predict selected positions from conditions; never pass labels into the numerical network."""
        ...

    def generate(self, condition: Encoded, checkpoint: Path, seed: int) -> Encoded:
        """Validate checkpoint ModelSpec, use valid_mask, then decode consistently with training."""
        ...


class MidiMerger(Protocol):
    def merge(self, source: MidiDocument, context: MusicContext, segment: Segment) -> MidiDocument:
        """Replace B with the declared boundary policy; preserve unrelated A/C events.

        Incoming notes may be truncated/continued; original outgoing tails may be
        removed. Changes to these notes and direct pedal tails must be reported.
        Tempo, programs/controllers and unrelated notes remain unchanged.
        """
        ...


class IntegrityValidator(Protocol):
    def validate(self, source: MidiDocument, result: MidiDocument, context: MusicContext) -> None:
        """Reject invalid MIDI or unrelated event/state changes, allowing reported boundary differences."""
        ...


class DataModule(Protocol):
    def prepare(self, config: TrainingConfig) -> DatasetSplits: ...
    def batches(self, split: str, epoch: int, seed: int) -> Iterable[Batch]:
        """Yield raw Batch(tuple[TrainingExample, ...], weight).

        Training uses POP909 only. HumTrans may supply evaluation samples or a
        TRAIN-only error bank, but never supervised optimizer batches.
        """
        ...


class TrainingEngine(Protocol):
    def initialize(self, config: TrainingConfig, model: ConditionalInfillingModel,
                   losses: "LossComposer") -> None:
        """Bind shared model/losses; own optimizer, scheduler and train/eval mode."""
        ...
    def train_step(self, batch: Batch) -> Mapping[str, float]:
        """Own forward, loss, backward, optimizer and scheduler; return metric means."""
        ...
    def validation_step(self, batch: Batch) -> Mapping[str, float]:
        """Run in eval/no-grad; include generated-output metrics used for selection."""
        ...


class Checkpoints(Protocol):
    def save(self, path: Path, engine: TrainingEngine, config: TrainingConfig, state: TrainingState) -> None:
        """Atomic save including spec, optimizer/scheduler, RNGs and split/preprocessing versions."""
        ...
    def restore(self, path: Path, engine: TrainingEngine, config: TrainingConfig) -> TrainingState:
        """Reject missing architecture/incompatible ModelSpec/config/splits; restore full state."""
        ...


class Evaluator(Protocol):
    def evaluate(self, data: DataModule, batch_builder: "TrainingBatchBuilder",
                 model: ConditionalInfillingModel, checkpoint: Path, split: str, seed: int,
                 spec: ModelSpec) -> Mapping[str, float]:
        """Use batch_builder with fixed epoch=0, then free-running model.generate.

        Never forward clean target labels to generate; use only masked music
        context and separate humming condition. Expand sounding notes before slicing; never fit on test.
        """
        ...


class MidiAugmenter(Protocol):
    """May implement encode_augmented(original, augmented, humming, spec, tokenizer).

    The optional hook preserves pre-transposition stream roles during tokenization;
    humming must still be derived from the actually shifted melody.
    """
    def augment(self, example: TrainingExample, seed: int) -> TrainingExample:
        """Train POP909 only. Jointly transpose context/target/chords and scale velocity.

        Run before melody extraction and token quantization/mask encoding. Never change split,
        target duration or source role. Reject transpositions outside valid range.
        """
        ...


class MelodyExtractor(Protocol):
    def extract(self, target: Segment) -> Melody: ...


class HummingConditionBuilder(Protocol):
    def build(self, melody: Melody, *, split: str, seed: int) -> HummingCondition:
        """Build simulated humming with parameter noise or train-only error-bank transfer.

        Error bank is fitted using HumTrans TRAIN only. Validation/test must use a
        fixed policy without fitting. Real HumTrans conditions bypass this builder.
        """
        ...


class TrainingBatchBuilder(Protocol):
    def build(self, batch: Batch, *, split: str, epoch: int, seed: int,
              batch_index: int, spec: ModelSpec) -> Batch: ...


class LossComposer(Protocol):
    def compute(self, predictions: object, batch: Batch, *, progress: float,
                include_style: bool = True) -> Mapping[str, object]:
        """Differentiable total + components: POP909 CE and optional style loss.

        Total = POP909 CE + style_weight(progress) * style loss; no real-humming
        term or weight. Reject HumTrans supervision. Apply supervision/padding
        masks and configured weights/schedules. Return
        adapter-owned tensors; TrainingEngine converts reporting metrics to floats.
        include_style=False is for the one-frame prefix CE diagnostic only.
        """
        ...
