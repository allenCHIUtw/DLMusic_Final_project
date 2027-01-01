"""Local MIDI replacement with an explicit permissive boundary-note contract."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, replace
from math import isclose, isfinite

from hum2edit.domain import NoteTie, PipelineError
from .inference import role_channels
from .midi import MidiSource, MidoMidiIO, _note_order
from .sounding import note_key, sounding_spans

BOUNDARY_POLICY = 'replace-gap-truncate-left-drop-right-tails-v1'


def _ticks(source, context):
    if not isinstance(source.source_data, MidiSource):
        raise PipelineError('Original PPQ MIDI event snapshot is required for local replacement')
    ppq = source.source_data.ticks_per_beat
    start, end = round(context.start*ppq), round(context.end*ppq)
    if not (isclose(start, context.start*ppq, abs_tol=1e-6)
            and isclose(end, context.end*ppq, abs_tol=1e-6) and 0 <= start < end):
        raise PipelineError('Gap boundaries must be representable at source PPQ resolution')
    return ppq, start, end


def _intersects(key, start, end):
    return key[3] < end and key[4] > start


def _json_note(note):
    return asdict(note)


class LocalMidiMerger:
    def __init__(self):
        self.configure()

    def configure(self, pr_routes=None):
        routes = pr_routes or {'MELODY': 'MELODY', 'BASS': 'BRIDGE', 'HARM': 'PIANO'}
        if (not isinstance(routes, Mapping) or set(routes) != {'MELODY', 'BASS', 'HARM'}
                or any(v not in ('MELODY', 'BRIDGE', 'PIANO') for v in routes.values())
                or routes['MELODY'] != 'MELODY'):
            raise PipelineError('pr_routes must map MELODY/BASS/HARM to source roles, keeping MELODY unchanged')
        self.pr_routes = dict(routes)

    def merge(self, source, context, segment):
        ppq, start, end = _ticks(source, context)
        if not isclose(segment.duration, context.end-context.start, abs_tol=1e-8):
            raise PipelineError('Replacement duration differs from the selected gap')
        mapping = {r.role: r.track for r in context.track_roles}
        if set(mapping) != {'MELODY', 'BRIDGE', 'PIANO'}:
            raise PipelineError('Merger needs explicit source role mapping')
        channels = role_channels(source, context.track_roles)
        output_roles = {r.track: r.role for r in segment.track_roles}
        is_pr = set(output_roles.values()) == {'MELODY', 'BASS', 'HARM'}
        if not is_pr and set(output_roles.values()) != {'MELODY', 'BRIDGE', 'PIANO'}:
            raise PipelineError('Replacement needs explicit PR or roll track roles')
        kept, left, changes = [], [], []
        for note in source.notes:
            key = note_key(note, ppq)
            if not _intersects(key, start, end):
                kept.append(note)
                continue
            if key[3] < start:
                left.append(replace(note, duration=(start-key[3])/ppq))
            changes.append({'original': _json_note(note),
                            'action': 'truncate-left' if key[3] < start else 'remove',
                            'crosses_start': key[3] < start, 'crosses_end': key[4] > end})
        ties = Counter(segment.ties_in)
        generated = []
        for note in segment.notes:
            if note.track not in output_roles or note.start < 0 or note.start+note.duration > segment.duration+1e-8:
                raise PipelineError('Replacement note exceeds B or has an unknown role')
            role = output_roles[note.track]
            track = mapping[self.pr_routes[role] if is_pr else role]
            channel = channels[track]
            tied = ties[NoteTie.of(note)] > 0
            if tied:
                if not isclose(note.start, 0, abs_tol=1e-8):
                    raise PipelineError('Incoming tie must start at B origin')
                # PR bass may have originated on either accompaniment track;
                # visible incoming-note identity takes precedence over new-note routing.
                candidates = [(i, old) for i, old in enumerate(left) if old.pitch == note.pitch
                              and (old.track != mapping['MELODY'] if is_pr and role == 'BASS' else old.track == track)]
                if len(candidates) != 1:
                    raise PipelineError('Incoming tie has missing or ambiguous visible boundary note')
                i, incoming = candidates[0]
                off = round((context.start+note.duration)*ppq)
                if off <= start or off > end:
                    raise PipelineError('Incoming continuation is invalid at source tick resolution')
                left[i] = replace(incoming, duration=(off-round(incoming.start*ppq))/ppq)
                ties[NoteTie.of(note)] -= 1
                continue
            on = round((context.start+note.start)*ppq)
            off = round((context.start+note.start+note.duration)*ppq)
            if not start <= on < off <= end:
                raise PipelineError('Generated note is outside B or becomes zero-length at source PPQ')
            generated.append(replace(note, track=track, channel=channel, start=on/ppq, duration=(off-on)/ppq))
        if any(ties.values()):
            raise PipelineError('Replacement declares unmatched incoming ties')
        self.last_report = {'boundary_policy': BOUNDARY_POLICY, 'gap_beats': [context.start, context.end],
                            'source_roles': mapping, 'source_channels': channels,
                            'pr_routes': self.pr_routes if is_pr else None,
                            'affected_source_notes': changes, 'affected_source_note_count': len(changes),
                            'new_note_count': len(generated), 'incoming_continuation_count': len(segment.ties_in),
                            'right_tails_restored': False}
        return replace(source, notes=tuple(sorted(kept+left+generated, key=_note_order)),
                       track_roles=context.track_roles)


def _immutable_stream(snapshot, immutable):
    remaining = Counter(immutable)
    indices = set()
    for binding in snapshot.note_bindings:
        key = note_key(binding.note, snapshot.ticks_per_beat)
        if remaining[key]:
            indices.update(((binding.note.track, binding.on_index), (binding.note.track, binding.off_index)))
            remaining[key] -= 1
    if any(remaining.values()):
        raise PipelineError('Unrelated A/C note was removed or changed')
    return tuple(tuple((e.tick, e.data, e.is_meta) for index, e in enumerate(track)
                       if e.message().type != 'end_of_track'
                       and (e.message().type not in ('note_on', 'note_off') or (track_id, index) in indices))
                 for track_id, track in enumerate(snapshot.tracks))


class LocalIntegrityValidator:
    """Check exact unrelated events plus note/CC64/CC121 state; permit direct boundary differences."""
    def __init__(self, midi=None):
        self.midi = midi or MidoMidiIO(note_overlap='fifo', global_conflicts='last')
        self.last_report = None

    def check_source(self, source, context):
        _ticks(source, context)
        # Check controller support before running the model or writing an output.
        sounding_spans(source.source_data)

    def validate(self, source, result, context):
        ppq, start, end = _ticks(source, context)
        original = source.source_data
        if not isinstance(result.source_data, MidiSource):
            raise PipelineError('Result lost its original MIDI event snapshot')
        # Materialize in memory even before disk I/O: never trust a stale note/event view.
        actual = self.midi._read(self.midi._write(result))
        snapshot = actual.source_data
        if (snapshot.file_type != original.file_type or snapshot.ticks_per_beat != ppq
                or snapshot.charset != original.charset or len(snapshot.tracks) != len(original.tracks)):
            raise PipelineError('MIDI type/PPQ/charset/track structure changed')
        source_keys = Counter(note_key(n, ppq) for n in source.notes)
        immutable = Counter({k: count for k, count in source_keys.items() if not _intersects(k, start, end)})
        actual_keys = Counter(note_key(n, ppq) for n in actual.notes)
        if immutable - actual_keys:
            raise PipelineError('Unrelated A/C note was changed')
        extras = actual_keys - immutable
        incoming = Counter((k[0], k[1], k[2], k[3], k[5]) for k, count in source_keys.items()
                           for _ in range(count) if _intersects(k, start, end) and k[3] < start)
        for key, count in extras.items():
            if start <= key[3] < key[4] <= end:
                continue
            identity = (key[0], key[1], key[2], key[3], key[5])
            if key[3] < start <= key[4] <= end and incoming[identity] >= count:
                incoming[identity] -= count
            else:
                raise PipelineError('Unexpected note change outside B and its permitted incoming continuations')
        if _immutable_stream(original, immutable) != _immutable_stream(snapshot, immutable):
            raise PipelineError('Unrelated note events, metadata, or their within-tick order changed')
        for a, b in zip(original.tracks, snapshot.tracks):
            old_end, new_end = max((e.tick for e in a), default=0), max((e.tick for e in b), default=0)
            if not old_end <= new_end <= max(old_end, end):
                raise PipelineError('Original trailing silence was shortened or extended outside B')
        before, after = sounding_spans(original), sounding_spans(snapshot)
        for key, count in immutable.items():
            if sorted(before[key]) != sorted(after.get(key, [])) or len(after.get(key, [])) != count:
                raise PipelineError('Unrelated note sounding state changed')
        def tails(spans, edited_keys):
            out = []
            for key in edited_keys:
                for stop in spans.get(key, []):
                    if stop > end:
                        out.append({'track': key[0], 'channel': key[1], 'pitch': key[2],
                                    'on_tick': key[3], 'key_off_tick': key[4],
                                    'sounding_end_tick': stop if isfinite(stop) else 'held-at-eof'})
            return out
        self.last_report = {'passed': True, 'boundary_policy': BOUNDARY_POLICY,
                            'gap_ticks': [start, end], 'ticks_per_beat': ppq,
                            'unrelated_notes_preserved': sum(immutable.values()),
                            'non_note_events_and_order_preserved': True,
                            'unrelated_note_and_cc64_state_preserved': True,
                            'source_permitted_tails': tails(before, source_keys-immutable),
                            'result_permitted_tails': tails(after, extras),
                            'sounding_scope': 'Symbolic reader FIFO voices + channel-global CC64 >=64 + CC121 damper reset; no acoustic/envelope equivalence'}
