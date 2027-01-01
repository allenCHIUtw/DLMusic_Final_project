"""Framework-independent contracts shared by training, inference and API adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Mapping


class PipelineError(RuntimeError):
    """An expected workflow failure suitable for a CLI/API diagnostic."""


class ModulesUnavailable(PipelineError):
    def __init__(self, modules: list[str]):
        self.modules = modules
        super().__init__("Modules not implemented/configured: " + ", ".join(modules))


@dataclass(frozen=True)
class BarRange:
    """Zero-based, half-open [start, end) interval."""
    start: int
    end: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("Expected integer bar range 0 <= start < end")


@dataclass(frozen=True)
class ModelSpec:
    """Versioned representation and decoding policy must match a checkpoint."""
    representation: str = "grid16-four-stream-v2"
    decoding: str = "masked-prediction"
    architecture: str = "v3-ah-bidirectional"

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in (self.representation, self.decoding, self.architecture)):
            raise ValueError("Representation, decoding and architecture identifiers must be nonempty")


@dataclass(frozen=True)
class Note:
    """Beats, never seconds/ticks. start is absolute except inside melody/segment."""
    pitch: int
    start: float
    duration: float
    velocity: int
    track: int = 0
    channel: int = 0

    def __post_init__(self):
        if any(type(v) is not int for v in (self.pitch, self.velocity, self.track, self.channel)):
            raise ValueError("MIDI pitch/velocity/track/channel must be integers")
        if not (0 <= self.pitch <= 127 and 1 <= self.velocity <= 127):
            raise ValueError("Invalid MIDI pitch/velocity")
        if not (isfinite(self.start) and self.start >= 0 and isfinite(self.duration) and self.duration > 0):
            raise ValueError("Invalid note timing")
        if self.track < 0 or not 0 <= self.channel <= 15:
            raise ValueError("Invalid track/channel")


@dataclass(frozen=True)
class NoteTie:
    """Identity of an already sounding note at a cut, without hidden onset/offset."""
    pitch: int
    track: int
    channel: int

    @classmethod
    def of(cls, note: Note) -> "NoteTie":
        return cls(note.pitch, note.track, note.channel)


@dataclass(frozen=True)
class TrackRole:
    track: int
    role: str

    def __post_init__(self):
        if type(self.track) is not int or self.track < 0 or not isinstance(self.role, str) or not self.role:
            raise ValueError("Invalid track role")


@dataclass(frozen=True)
class ChordSpan:
    """Unquantized chord annotation in absolute quarter-note beats.

    Quality is a label (e.g. maj, min7, N), not a frozen vocabulary index.
    root=None with quality=N explicitly denotes no chord; tonic/mode may be unknown.
    """
    start: float
    end: float
    root: int | None
    quality: str
    tonic: int | None = None
    mode: str | None = None

    def __post_init__(self):
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("Invalid chord beat interval")
        if not isinstance(self.quality, str) or not self.quality.strip():
            raise ValueError("Chord quality must be a nonempty label")
        for value in (self.root, self.tonic):
            if value is not None and (type(value) is not int or not 0 <= value < 12):
                raise ValueError("Chord root/tonic must be pitch classes 0..11 or None")
        if (self.root is None) != (self.quality == "N"):
            raise ValueError("No-chord must use root=None and quality=N")
        if self.mode not in (None, "maj", "min"):
            raise ValueError("Chord mode must be maj, min or None")


@dataclass(frozen=True)
class PitchClassChordSpan:
    """An external chord pitch-class set on absolute quarter-note beats.

    Missing spans mean unknown. An explicit empty set means known no-chord.
    """
    start: float
    end: float
    pitch_classes: tuple[int, ...]

    def __post_init__(self):
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError('Invalid pitch-class chord interval')
        if (not isinstance(self.pitch_classes, tuple)
                or any(type(p) is not int or not 0 <= p < 12 for p in self.pitch_classes)
                or tuple(sorted(set(self.pitch_classes))) != self.pitch_classes):
            raise ValueError('Expected sorted unique chord pitch classes')


@dataclass(frozen=True)
class ChordCondition:
    """Explicit external condition; inference defaults to none.

    Dataset annotations are exposed only by the opt-in CL training/evaluation
    adapter, with source=dataset_annotation. Inference never auto-copies labels.
    """
    spans: tuple[ChordSpan, ...] = ()
    encoding: str = "none"
    source: str = "none"
    pitch_class_spans: tuple[PitchClassChordSpan, ...] = ()

    def __post_init__(self):
        if self.encoding not in ("none", "abs", "rel", "pcset"):
            raise ValueError("Chord encoding must be none, abs, rel or pcset")
        if (not isinstance(self.pitch_class_spans, tuple)
                or any(not isinstance(s, PitchClassChordSpan) for s in self.pitch_class_spans)):
            raise ValueError("Expected pitch-class chord spans")
        if not isinstance(self.spans, tuple) or any(not isinstance(s, ChordSpan) for s in self.spans):
            raise ValueError("Expected a tuple of ChordSpan")
        if self.encoding == "pcset":
            if self.spans or self.source not in ("user", "visible_context", "dataset_annotation"):
                raise ValueError("Pitch-class chords require an explicit source and no root/quality spans")
            if any(a.end > b.start for a, b in zip(self.pitch_class_spans, self.pitch_class_spans[1:])):
                raise ValueError("Pitch-class chord spans must be ordered and non-overlapping")
            return
        if self.pitch_class_spans:
            raise ValueError("Pitch-class spans require pcset encoding")
        if self.encoding == "none":
            if self.spans or self.source != "none":
                raise ValueError("Disabled chord condition must have no spans/source")
        elif self.source not in ("user", "visible_context") or not self.spans:
            raise ValueError("Enabled chord condition requires spans and user/visible_context source")
        if self.encoding == "rel" and any(s.tonic is None or s.mode is None for s in self.spans):
            raise ValueError("Relative chords require explicit tonic and mode")
        if any(a.end > b.start for a, b in zip(self.spans, self.spans[1:])):
            raise ValueError("Chord spans must be ordered and non-overlapping")


@dataclass(frozen=True)
class MidiDocument:
    notes: tuple[Note, ...]
    bar_edges: tuple[float, ...]
    # Adapter-owned MIDI events, tempo map and metadata for lossless merging.
    source_data: object = None
    # Raw dataset labels are separate from inference-visible conditions.
    chord_annotations: tuple[ChordSpan, ...] = ()
    track_roles: tuple[TrackRole, ...] = ()
    pitch_class_chord_annotations: tuple[PitchClassChordSpan, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.pitch_class_chord_annotations, tuple)
                or any(not isinstance(s, PitchClassChordSpan) for s in self.pitch_class_chord_annotations)):
            raise ValueError("Expected raw pitch-class chord spans")
        if not isinstance(self.chord_annotations, tuple) or any(
                not isinstance(span, ChordSpan) for span in self.chord_annotations):
            raise ValueError("Expected a tuple of raw ChordSpan annotations")
        if len(self.bar_edges) < 2 or any(not isfinite(t) or t < 0 for t in self.bar_edges):
            raise ValueError("Expected finite bar boundaries")
        if any(b <= a for a, b in zip(self.bar_edges, self.bar_edges[1:])):
            raise ValueError("Bar boundaries must increase")


@dataclass(frozen=True)
class MusicContext:
    """Only visible A/C notes, clipped at the gap. Never contains clean target B."""
    before: tuple[Note, ...]
    after: tuple[Note, ...]
    start: float
    end: float
    chord_condition: ChordCondition = field(default_factory=ChordCondition)
    ties_before: tuple[NoteTie, ...] = ()
    ties_after: tuple[NoteTie, ...] = ()
    window_ties_in: tuple[NoteTie, ...] = ()
    window_ties_out: tuple[NoteTie, ...] = ()
    track_roles: tuple[TrackRole, ...] = ()
    window_start: float | None = None
    window_end: float | None = None

    def __post_init__(self):
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("Both window bounds must be supplied")
        if self.window_start is not None and not (
                isfinite(self.window_start) and isfinite(self.window_end)
                and 0 <= self.window_start <= self.start < self.end <= self.window_end):
            raise ValueError("Invalid visible window bounds")
        if not isinstance(self.chord_condition, ChordCondition):
            raise ValueError("Expected an explicit ChordCondition")
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("Invalid target beat interval")
        if any(n.start + n.duration > self.start + 1e-8 for n in self.before):
            raise ValueError("Before-context leaks into hidden target")
        if any(n.start < self.end - 1e-8 for n in self.after):
            raise ValueError("After-context leaks into hidden target")


@dataclass(frozen=True)
class Melody:
    """Aligned notes relative to target start; alignment uses no target MIDI notes."""
    notes: tuple[Note, ...]
    duration: float
    ties_in: tuple[NoteTie, ...] = ()
    ties_out: tuple[NoteTie, ...] = ()


@dataclass(frozen=True)
class HummingCondition:
    """Continuous quarter-beat pitch trace; unvoiced pitch is None, never rounded MIDI."""
    pitch: tuple[float | None, ...]
    onset: tuple[bool, ...]
    duration: float
    source: str = "parametric-pr-v1"
    parameter_source: str = "preset-unfitted"
    parameter_sha256: str | None = None
    seed: int = 0
    sigma: float = 0.0

    def __post_init__(self):
        if (not isfinite(self.duration) or self.duration <= 0
                or abs(self.duration * 4 - round(self.duration * 4)) > 1e-7
                or len(self.pitch) != round(self.duration * 4) or len(self.onset) != len(self.pitch)):
            raise ValueError("Humming trace must match the quarter-beat duration")
        if any(p is not None and not isfinite(p) for p in self.pitch):
            raise ValueError("Humming pitch must be finite or None")
        if any(type(o) is not bool or (o and p is None) for p, o in zip(self.pitch, self.onset)):
            raise ValueError("Humming onset requires a voiced step")
        if not isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("Humming sigma must be finite and nonnegative")


@dataclass(frozen=True)
class Encoded:
    """Adapter-owned tokens/tensors, with an explicit validity mask for padding."""
    values: object
    valid_mask: object
    spec: ModelSpec


@dataclass(frozen=True)
class Segment:
    """Replacement/target notes relative to target start; ties distinguish clipped onsets."""
    notes: tuple[Note, ...]
    duration: float
    ties_in: tuple[NoteTie, ...] = ()
    ties_out: tuple[NoteTie, ...] = ()
    track_roles: tuple[TrackRole, ...] = ()


@dataclass(frozen=True)
class TrainingExample:
    """Clean target B is kept separate from the visible A/C context.

    POP909 supplies supervised melody + accompaniment training targets.
    HumTrans examples carry aligned real humming for evaluation only, never
    optimizer training. All local notes use beats.
    """
    context: MusicContext
    target: Segment
    source: str = "pop909"
    real_humming: Melody | None = None
    sample_id: str = ""
    song_id: str = ""
    group_id: str = ""

    def __post_init__(self):
        if self.source not in ("pop909", "humtrans"):
            raise ValueError("Training source must be pop909 or humtrans")
        if (self.source == "humtrans") != (self.real_humming is not None):
            raise ValueError("Only HumTrans examples must carry real humming")
        duration = self.context.end - self.context.start
        for segment in (self.target, self.real_humming):
            if segment is None:
                continue
            if not isfinite(segment.duration) or abs(segment.duration - duration) > 1e-8:
                raise ValueError("Training target/humming duration must match context gap")
            if any(n.start + n.duration > duration + 1e-8 for n in segment.notes):
                raise ValueError("Training notes exceed target interval")

@dataclass(frozen=True)
class InferenceRequest:
    source: Path
    humming: Path
    output: Path
    bars: BarRange
    checkpoint: Path
    humming_kind: str = "midi"
    seed: int = 0
    spec: ModelSpec = field(default_factory=ModelSpec)
    inference_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if self.humming_kind not in ("midi", "audio"):
            raise ValueError("humming_kind must be midi or audio")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.output.resolve() in {p.resolve() for p in (self.source, self.humming, self.checkpoint)}:
            raise ValueError("Output must not overwrite an input/checkpoint")
        if (not isinstance(self.inference_options, Mapping)
                or set(self.inference_options)-{'source_roles', 'pr_routes', 'humming_alignment'}):
            raise ValueError('Unknown inference options; use source_roles, pr_routes, humming_alignment')


@dataclass(frozen=True)
class Batch:
    """Payload includes conditioning, clean targets and their distinct padding/loss masks."""
    payload: object
    weight: int

    def __post_init__(self):
        if type(self.weight) is not int or self.weight <= 0:
            raise ValueError("Batch metric weight must be a positive integer")


@dataclass(frozen=True)
class DatasetSplits:
    """Song IDs, split before windowing. Include every enabled training source."""
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def validate(self):
        groups = [set(self.train), set(self.validation), set(self.test)]
        if any(not group for group in groups):
            raise PipelineError("Train/validation/test song sets must all be nonempty")
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise PipelineError("Song IDs overlap between dataset splits")


@dataclass(frozen=True)
class TrainingConfig:
    data_root: Path
    output_dir: Path
    epochs: int = 80
    patience: int = 10
    seed: int = 0
    selection_metric: str = "loss"
    minimize: bool = True
    spec: ModelSpec = field(default_factory=ModelSpec)
    resume: Path | None = None
    adapter_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.epochs) is not int or type(self.patience) is not int or min(self.epochs, self.patience) < 1:
            raise ValueError("epochs and patience must be positive integers")
        if not isinstance(self.selection_metric, str) or not self.selection_metric.strip():
            raise ValueError("selection_metric must be nonempty")
        if type(self.minimize) is not bool or type(self.seed) is not int or self.seed < 0:
            raise ValueError("minimize must be boolean and seed must be a nonnegative integer")
        if not isinstance(self.adapter_options, Mapping):
            raise ValueError("adapter_options must be a mapping")


@dataclass(frozen=True)
class TrainingState:
    epoch: int = 0
    best: float | None = None
    bad_epochs: int = 0
    history: tuple[Mapping[str, object], ...] = ()

