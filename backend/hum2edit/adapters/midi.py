"""PPQ MIDI I/O, independent of POP909 annotations and token representation.

Notes describe key-down durations, not pedal-extended sounding durations.
Untouched events retain tick, track and within-tick order; file bytes may differ.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path

import mido

from hum2edit.domain import MidiDocument, Note, PipelineError


@dataclass(frozen=True)
class MidiEvent:
    tick: int
    data: tuple[int, ...]
    is_meta: bool

    def message(self):
        cls = mido.MetaMessage if self.is_meta else mido.Message
        return cls.from_bytes(list(self.data))


@dataclass(frozen=True)
class TempoChange:
    tick: int
    microseconds_per_beat: int


@dataclass(frozen=True)
class MeterChange:
    tick: int
    numerator: int
    denominator: int


@dataclass(frozen=True)
class NoteBinding:
    note: Note
    on_index: int
    off_index: int


@dataclass(frozen=True)
class MidiSource:
    """Immutable source snapshot for merging and musical-event-preserving writes."""
    file_type: int
    ticks_per_beat: int
    charset: str
    tracks: tuple[tuple[MidiEvent, ...], ...]
    track_names: tuple[str, ...]
    tempo_map: tuple[TempoChange, ...]
    meter_map: tuple[MeterChange, ...]
    note_bindings: tuple[NoteBinding, ...]
    diagnostics: tuple[str, ...] = ()

    def beat_to_seconds(self, beat: float) -> float:
        if not isfinite(beat) or beat < 0:
            raise ValueError("Expected a finite nonnegative beat")
        tick = beat * self.ticks_per_beat
        elapsed = 0.0
        for i, change in enumerate(self.tempo_map):
            end = min(tick, self.tempo_map[i+1].tick) if i+1 < len(self.tempo_map) else tick
            elapsed += max(0, end-change.tick) * change.microseconds_per_beat / self.ticks_per_beat / 1e6
            if end == tick:
                break
        return elapsed

    def seconds_to_beat(self, seconds: float) -> float:
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Expected finite nonnegative seconds")
        remaining = seconds
        for i, change in enumerate(self.tempo_map):
            rate = change.microseconds_per_beat / 1e6
            if i+1 < len(self.tempo_map):
                beats = (self.tempo_map[i+1].tick-change.tick) / self.ticks_per_beat
                if remaining > beats * rate:
                    remaining -= beats * rate
                    continue
            return change.tick / self.ticks_per_beat + remaining / rate
        raise AssertionError("Tempo map must start at zero")


def _bar_edges(meters: tuple[MeterChange, ...], last_tick: int, ppq: int) -> tuple[float, ...]:
    """Quarter-note beats; meter changes inside a bar end that partial bar.

    Include a final full/partial bar covering all events, and one bar for empty files.
    Repeated declarations of the current meter do not restart the bar.
    """
    edges = [Fraction(0)]
    position, index = Fraction(0), 0
    limit = Fraction(last_tick, ppq)
    while position < limit or len(edges) == 1:
        current = meters[index]
        length = Fraction(4 * current.numerator, current.denominator)
        following = Fraction(meters[index+1].tick, ppq) if index+1 < len(meters) else None
        end = position + length
        if following is not None and following <= end:
            end = following
            index += 1
        edges.append(end)
        position = end
    return tuple(float(edge) for edge in edges)


def _normalize_map(values, kind, policy, diagnostics):
    # Conflicting global declarations at the same tick are ambiguous in type-1 MIDI.
    grouped = {}
    for tick, value in values:
        if tick in grouped and grouped[tick] != value:
            message = f"Conflicting {kind} events at tick {tick}"
            if policy == "reject":
                raise PipelineError(message)
            diagnostics.append(message + "; last track/event wins")
        grouped[tick] = value
    return grouped


class MidoMidiIO:
    """Strict type-0/1 reader and writer implementing ports.MidiIO.

    Reject SMPTE/type-2 timing, dangling note-ons and unmatched note-offs.
    Overlaps/global conflicts default to rejection; explicit FIFO/last policies
    preserve raw events and record each resolution in source diagnostics.
    """

    def __init__(self, *, note_overlap="reject", global_conflicts="reject", malformed_notes="reject"):
        if (note_overlap not in ("reject", "fifo")
                or global_conflicts not in ("reject", "last")
                or malformed_notes not in ("reject", "ignore")):
            raise ValueError("Unknown MIDI resolution policy")
        self.note_overlap = note_overlap
        self.global_conflicts = global_conflicts
        self.malformed_notes = malformed_notes

    def read(self, path: Path) -> MidiDocument:
        try:
            mid = mido.MidiFile(path)
            return self._read(mid)
        except PipelineError:
            raise
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            raise PipelineError(f"Cannot read MIDI {path}: {exc}") from exc

    def _read(self, mid) -> MidiDocument:
        if mid.type not in (0, 1) or mid.ticks_per_beat <= 0:
            raise PipelineError("Only synchronous type-0/1 PPQ MIDI is supported")
        tracks, bindings, tempos, meters, names = [], [], [], [], []
        diagnostics = []
        last_tick = 0
        for track_id, track in enumerate(mid.tracks):
            events, active, tick = [], {}, 0
            names.append(track.name)
            for index, msg in enumerate(track):
                if type(msg.time) is not int or msg.time < 0:
                    raise PipelineError("MIDI delta ticks must be nonnegative integers")
                tick += msg.time
                events.append(MidiEvent(tick, tuple(msg.bytes()), msg.is_meta))
                if msg.type == 'set_tempo':
                    if msg.tempo <= 0:
                        raise PipelineError("MIDI tempo must be positive")
                    tempos.append((tick, msg.tempo))
                elif msg.type == 'time_signature':
                    if msg.numerator <= 0 or msg.denominator <= 0:
                        raise PipelineError("Invalid MIDI meter")
                    meters.append((tick, (msg.numerator, msg.denominator)))
                elif msg.type in ('note_on', 'note_off'):
                    key = (msg.channel, msg.note)
                    if msg.type == 'note_on' and msg.velocity > 0:
                        if key in active:
                            message = f"Ambiguous overlapping note: track={track_id}, channel/pitch={key}"
                            if self.note_overlap == "reject":
                                raise PipelineError(message)
                            diagnostics.append(message + "; FIFO pairing")
                        active.setdefault(key, deque()).append((tick, msg.velocity, index))
                    else:
                        if key not in active:
                            message = f"Unmatched note-off: track={track_id}, channel/pitch={key}"
                            if self.malformed_notes == "reject":
                                raise PipelineError(message)
                            diagnostics.append(message + "; ignored")
                            continue
                        on, velocity, on_index = active[key].popleft()
                        if not active[key]:
                            del active[key]
                        if tick <= on:
                            message = "Nonpositive MIDI note duration"
                            if self.malformed_notes == "reject":
                                raise PipelineError(message)
                            diagnostics.append(f"{message}: track={track_id}, channel/pitch={key}; ignored")
                            continue
                        note = Note(msg.note, on/mid.ticks_per_beat, (tick-on)/mid.ticks_per_beat,
                                    velocity, track_id, msg.channel)
                        bindings.append(NoteBinding(note, on_index, index))
            if active:
                message = f"Unclosed note-on in track {track_id}"
                if self.malformed_notes == "reject":
                    raise PipelineError(message)
                diagnostics.append(message + "; ignored")
            last_tick = max(last_tick, tick)
            tracks.append(tuple(events))
        tempo_values = {0: 500000} | _normalize_map(tempos, 'tempo', self.global_conflicts, diagnostics)
        meter_values = {0: (4, 4)} | _normalize_map(meters, 'time signature', self.global_conflicts, diagnostics)
        tempo_map = tuple(TempoChange(t, v) for t, v in sorted(tempo_values.items()))
        meter_map = []
        for t, (num, den) in sorted(meter_values.items()):
            if not meter_map or (num, den) != (meter_map[-1].numerator, meter_map[-1].denominator):
                meter_map.append(MeterChange(t, num, den))
        source = MidiSource(mid.type, mid.ticks_per_beat, mid.charset, tuple(tracks), tuple(names),
                            tempo_map, tuple(meter_map), tuple(bindings), tuple(diagnostics))
        notes = tuple(sorted((b.note for b in bindings), key=_note_order))
        return MidiDocument(notes, _bar_edges(source.meter_map, last_tick, mid.ticks_per_beat), source)

    def write(self, document: MidiDocument, path: Path) -> None:
        try:
            mid = self._write(document)
            mid.save(path)
        except PipelineError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise PipelineError(f"Cannot write MIDI {path}: {exc}") from exc

    def _write(self, document):
        source = document.source_data
        if source is not None and not isinstance(source, MidiSource):
            raise PipelineError("Unknown MIDI source_data; refusing to discard its events")
        ppq = source.ticks_per_beat if source else 480
        track_count = max(len(source.tracks) if source else 1,
                          max((n.track+1 for n in document.notes), default=1),
                          max((r.track+1 for r in document.track_roles), default=1))
        file_type = source.file_type if source else (0 if track_count == 1 else 1)
        if file_type == 0 and track_count > 1:
            file_type = 1
        mid = mido.MidiFile(type=file_type, ticks_per_beat=ppq, charset=source.charset if source else 'latin1')
        # Leave unchanged notes in their original positions relative to metadata/CCs.
        remaining = Counter(document.notes)
        removed = set()
        if source:
            for binding in source.note_bindings:
                if remaining[binding.note]:
                    remaining[binding.note] -= 1
                else:
                    removed.update(((binding.note.track, binding.on_index),
                                    (binding.note.track, binding.off_index)))
        additions = [[] for _ in range(track_count)]
        for note, count in remaining.items():
            if not count:
                continue
            on, off = round(note.start*ppq), round((note.start+note.duration)*ppq)
            if off <= on:
                raise PipelineError("Note duration becomes zero at MIDI tick resolution")
            for _ in range(count):
                additions[note.track].extend([
                    (on, 1, mido.Message('note_on', channel=note.channel, note=note.pitch, velocity=note.velocity)),
                    (off, -1, mido.Message('note_off', channel=note.channel, note=note.pitch, velocity=0)),
                ])
        for track_id in range(track_count):
            events, end_tick = [], 0
            if source is None:
                roles = [r.role for r in document.track_roles if r.track == track_id]
                if len(roles) > 1:
                    raise PipelineError("Multiple roles declared for one track")
                if roles:
                    events.append((0, 0, 0, mido.MetaMessage('track_name', name=roles[0])))
            if source and track_id < len(source.tracks):
                for order, event in enumerate(source.tracks[track_id]):
                    msg = event.message()
                    end_tick = max(end_tick, event.tick)
                    if msg.type != 'end_of_track' and (track_id, order) not in removed:
                        events.append((event.tick, 0, order, msg))
            # Added note-offs precede source events; added onsets follow source events.
            events.extend((tick, priority, order, msg) for order, (tick, priority, msg) in enumerate(additions[track_id]))
            track, previous = mido.MidiTrack(), 0
            for tick, _, _, msg in sorted(events, key=lambda e: e[:3]):
                track.append(msg.copy(time=tick-previous))
                previous = tick
            track.append(mido.MetaMessage('end_of_track', time=max(previous, end_tick)-previous))
            mid.tracks.append(track)
        # Validate new combinations too: writing must not create an unreadable note view.
        restored = self._read(mid)
        def tick_key(note):
            return (note.track, note.channel, note.pitch, round(note.start*ppq),
                    round((note.start+note.duration)*ppq), note.velocity)
        if Counter(map(tick_key, restored.notes)) != Counter(map(tick_key, document.notes)):
            raise PipelineError("MIDI event order cannot reproduce requested notes under the selected overlap policy")
        return mid


def _note_order(note):
    return (note.start, note.track, note.channel, note.pitch, note.duration, note.velocity)
