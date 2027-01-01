"""POP909-CL chord conditions: external pitch-class sets, quarter-beat sampling."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np

from hum2edit.domain import PitchClassChordSpan, PipelineError

CHORD_POLICY = 'cl-pcset-grid16-gap-start-v1'


@dataclass(frozen=True)
class ChordConfig:
    enabled: bool = False
    dropout: float = 0.15

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise PipelineError('chords.enabled must be boolean')
        if (isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float))
                or not math.isfinite(self.dropout) or not 0 <= self.dropout <= 1):
            raise PipelineError('chords.dropout must be in [0,1]')

    @classmethod
    def from_options(cls, options):
        values = options.get('chords', {})
        if not isinstance(values, dict) or set(values) - {'enabled', 'dropout'}:
            raise PipelineError('chords accepts enabled and dropout only; resolution is fixed at grid16')
        return cls(**values)


def pitch_class_spans(notes):
    """Sweep note edges; preserve duplicate-PC counts, omit unannotated silence."""
    events = defaultdict(Counter)
    for note in notes:
        events[note.start][note.pitch % 12] += 1
        events[note.start + note.duration][note.pitch % 12] -= 1
    active, spans = Counter(), []
    times = sorted(events)
    for i, start in enumerate(times[:-1]):
        active.update(events[start])
        pcs = tuple(sorted(pc for pc, count in active.items() if count > 0))
        end = times[i+1]
        if not pcs:
            continue
        if spans and spans[-1].end == start and spans[-1].pitch_classes == pcs:
            previous = spans.pop()
            start = previous.start
        spans.append(PitchClassChordSpan(start, end, pcs))
    return tuple(spans)


def grid_chords(context, padded, lo, hi):
    chord = np.zeros((padded, 12), dtype=np.float32)
    available = np.zeros(padded, dtype=bool)
    if context.chord_condition.encoding == 'none':
        return chord, available
    if context.chord_condition.encoding != 'pcset':
        raise PipelineError('Chord tokenization supports pcset only; abs/rel remain unavailable')
    # Sample at each grid start, using [start,end). Only B receives conditions.
    times = context.window_start + np.arange(padded) / 4
    for span in context.chord_condition.pitch_class_spans:
        selected = (times >= span.start) & (times < span.end)
        selected[:lo] = False
        selected[hi:] = False
        available[selected] = True
        for pc in span.pitch_classes:
            chord[selected, pc] = 1
    return chord, available
