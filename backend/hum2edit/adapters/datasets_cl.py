"""Corrected CL scores with opt-in external CHORDS conditions.

Point data_root at POP909_processed (NNN.mid and metadata.csv). Key labels are
unused. CHORDS stays outside score supervision; config may expose it as a
pitch-class condition during training/evaluation. Inference defaults to none.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import csv
import json
from pathlib import Path

import mido

from hum2edit.domain import ChordCondition, MidiDocument, PipelineError, TrackRole
from .chords import ChordConfig, CHORD_POLICY, pitch_class_spans
from .datasets import Pop909DataModule, PopSong, ROLES
from .midi import MidoMidiIO


def load_cl_song(path: Path, midi=None, metadata=None, *, include_chords=False) -> PopSong:
    raw = (midi or MidoMidiIO(note_overlap='fifo', global_conflicts='last')).read(path)
    source = raw.source_data
    if metadata is not None:
        initial = source.meter_map[0]
        if metadata['ppq'] != str(source.ticks_per_beat) or metadata['initial_meter'] != f'{initial.numerator}/{initial.denominator}':
            raise PipelineError('POP909-CL metadata and MIDI meter/PPQ disagree')
    mapping = tuple(TrackRole(i, name) for i, name in enumerate(source.track_names) if name in ROLES)
    if Counter(r.role for r in mapping) != Counter(ROLES):
        raise PipelineError('Expected exactly one MELODY, BRIDGE and PIANO track')
    allowed = {r.track for r in mapping}
    if any(n.track not in allowed and source.track_names[n.track] != 'CHORDS' for n in raw.notes):
        raise PipelineError('Unrecognized note-bearing track')
    notes = tuple(n for n in raw.notes if n.track in allowed)
    if not notes:
        raise PipelineError('No score notes')
    # MidoMidiIO supplies a default 4/4 map. CL must explicitly declare its meter.
    if not any(e.tick == 0 and e.is_meta and
               mido.MetaMessage.from_bytes(list(e.data)).type == 'time_signature'
               for track in source.tracks for e in track):
        raise PipelineError('POP909-CL requires an explicit initial time signature')
    # Ignore CHORDS tails/metadata-only silence when defining score extent.
    end = max(n.start + n.duration for n in notes)
    edges = tuple(x for x in raw.bar_edges if x <= end + 1e-8)
    if len(edges) < 2:
        raise PipelineError('No complete score bars')
    meter_starts = [m.tick / source.ticks_per_beat for m in source.meter_map]
    segments, start = [], None
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        meter = source.meter_map[bisect_right(meter_starts, a + 1e-9) - 1]
        valid = (meter.numerator, meter.denominator) == (4, 4) and abs(b - a - 4) < 1e-8
        if valid and start is None:
            start = i
        if not valid and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(edges) - 1))
    if not segments:
        raise PipelineError('No complete consecutive 4/4 bars')
    # Keep score notes for clipping/ties and detach the original MIDI snapshot.
    # CHORDS notes never enter score labels; the explicit opt-in path below
    # exposes only their pitch-class sets as external conditions.
    annotations = pitch_class_spans(tuple(n for n in raw.notes
        if source.track_names[n.track] == 'CHORDS')) if include_chords else ()
    doc = MidiDocument(notes, edges, track_roles=mapping, pitch_class_chord_annotations=annotations)
    melody_track = next(r.track for r in mapping if r.role == 'MELODY')
    melody = sorted((n for n in notes if n.track == melody_track), key=lambda n: (n.start, n.pitch, n.duration))
    if not melody:
        raise PipelineError('No melody notes')
    origin, pitch = melody[0].start, melody[0].pitch
    signature = [(round((n.start-origin)*4), round(n.duration*4), n.pitch-pitch) for n in melody]
    digest = sha256(json.dumps(signature, separators=(',', ':')).encode()).hexdigest()
    return PopSong(doc, tuple(segments), tuple(n.start for n in melody if n.start < edges[-1]),
                   digest, 0, 0, tuple((m.numerator, m.denominator) for m in source.meter_map),
                   source.diagnostics)


class Pop909CLDataModule(Pop909DataModule):
    """Same batches/examples contract as Pop909DataModule, with CL provenance.

    TrainingExample.source stays 'pop909' to retain augmentation/supervision
    contracts. Sample IDs, manifest version and filename distinguish the release.
    Existing original-data split ledgers intentionally fail version validation.
    """
    version = 'pop909-cl-notes-v1'
    manifest_name = 'pop909_cl_manifest_v1.json'
    sample_namespace = 'pop909-cl'
    timing_description = 'corrected MIDI quarter-note coordinates; complete 4/4 intervals; flagged pieces excluded'

    def prepare(self, config):
        self.chords = ChordConfig.from_options(config.adapter_options)
        splits = super().prepare(config)
        if self.chords.enabled:
            from hum2edit.workflows import write_json
            self.summary['chords'] = {'enabled': True, 'policy': CHORD_POLICY,
                'source': 'dataset_annotation', 'dropout': self.chords.dropout,
                'silence': 'unknown', 'resolution_beats': 0.25}
            write_json(config.output_dir/'data_summary.json', self.summary)
        return splits

    def _example_context(self, window, gap):
        context = super()._example_context(window, gap)
        if not self.chords.enabled:
            return context
        spans = tuple(replace(s, start=max(s.start, context.start), end=min(s.end, context.end))
                      for s in window.pitch_class_chord_annotations
                      if s.end > context.start and s.start < context.end)
        return replace(context, chord_condition=ChordCondition(encoding='pcset',
                       source='dataset_annotation', pitch_class_spans=spans))

    def _sources(self):
        path = self.root/'metadata.csv'
        try:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                required = {'piece_id', 'status', 'flags', 'initial_meter', 'ppq'}
                if not required.issubset(reader.fieldnames or ()):
                    raise PipelineError('Invalid POP909-CL metadata columns')
                rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as exc:
            raise PipelineError(f'Cannot read POP909-CL metadata: {exc}') from exc
        self.metadata = {}
        for row in rows:
            if any(not isinstance(row.get(key), str) for key in required):
                raise PipelineError('Incomplete POP909-CL metadata row')
            sid = row['piece_id']
            if not sid or len(sid) != 3 or not sid.isascii() or not sid.isdigit() or sid in self.metadata:
                raise PipelineError('Invalid or duplicate POP909-CL piece_id')
            if row['status'] not in ('released', 'missing'):
                raise PipelineError(f'Unknown POP909-CL status: {sid}')
            self.metadata[sid] = row
        extras = {p.stem for p in self.root.glob('*.mid')} - set(self.metadata)
        if extras:
            raise PipelineError(f'MIDI files absent from CL metadata: {sorted(extras)}')
        return [self._song_path(sid) for sid in sorted(self.metadata)]

    def _song_path(self, sid):
        return self.root/f'{sid}.mid'

    def _source_files(self, path):
        files = {'metadata.csv': sha256((self.root/'metadata.csv').read_bytes()).hexdigest()}
        if path.is_file():
            files[path.name] = sha256(path.read_bytes()).hexdigest()
        return files

    def _read_song(self, path):
        row = self.metadata[path.stem]
        if row['status'] != 'released':
            raise PipelineError('Missing from POP909-CL release')
        if row['flags'].strip():
            raise PipelineError(f"Flagged POP909-CL piece: {row['flags']}")
        if not path.is_file():
            raise PipelineError('Released POP909-CL MIDI is missing')
        return load_cl_song(path, self.midi, row, include_chords=getattr(self, "chords", ChordConfig()).enabled)
