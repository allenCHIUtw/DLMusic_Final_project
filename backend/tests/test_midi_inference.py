"""Real MIDI replacement invariants, relaxed boundary notes, and controller replay."""
from dataclasses import replace
import json

import mido
import pytest

from hum2edit.adapters.inference import InferenceContextBuilder, LocalBeatHummingAligner
from hum2edit.adapters.merging import LocalMidiMerger, LocalIntegrityValidator
from hum2edit.adapters.midi import MidoMidiIO, MidiEvent
from hum2edit.domain import (BarRange, InferenceRequest, MidiDocument, Note, NoteTie,
                             PipelineError, Segment, TrackRole)

IO = MidoMidiIO(note_overlap='fifo', global_conflicts='last')
ROLES = (TrackRole(1, 'MELODY'), TrackRole(2, 'BRIDGE'), TrackRole(3, 'PIANO'))


def save_events(path, tracks, ppq=480):
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    for events in tracks:
        track = mido.MidiTrack()
        previous = 0
        for beat, msg in sorted(events, key=lambda e: e[0]):
            tick = round(beat*ppq)
            track.append(msg.copy(time=tick-previous))
            previous = tick
        mid.tracks.append(track)
    mid.save(path)
    return IO.read(path)


def fixture_source(tmp_path, *, extra_cc=None, ppq=480, bars=4):
    tracks = [[(0, mido.MetaMessage('set_tempo', tempo=500000)),
               (0, mido.MetaMessage('time_signature', numerator=4, denominator=4)),
               (6, mido.MetaMessage('set_tempo', tempo=600000)),
               (9, mido.MetaMessage('lyrics', text='keep metadata'))]]
    for role, channel, notes in [
            ('MELODY', 0, [(60, 0, 2), (61, 3, 5), (62, 5, 10), (63, 2.5, 10.5), (64, 8, 9)]),
            ('BRIDGE', 1, [(36, 1, 2), (40, 4.5, 5.5)]),
            ('PIANO', 2, [(76, 3.25, 3.5), (79, 5, 6), (80, 9, 9.5)])]:
        events = [(0, mido.MetaMessage('track_name', name=role)),
                  (0, mido.Message('program_change', channel=channel, program=10+channel))]
        if role == 'PIANO':
            events += [(3, mido.Message('control_change', channel=channel, control=64, value=127)),
                       (10, mido.Message('control_change', channel=channel, control=64, value=0))]
            if extra_cc is not None:
                events += [(3, mido.Message('control_change', channel=channel, control=extra_cc, value=127))]
        for pitch, start, end in notes:
            events += [(start, mido.Message('note_on', channel=channel, note=pitch, velocity=80)),
                       (end, mido.Message('note_off', channel=channel, note=pitch, velocity=37))]
        tracks.append(events)
    for events in tracks:
        events.append((bars*4, mido.MetaMessage('end_of_track')))
    return save_events(tmp_path/'source.mid', tracks, ppq)


def replacement():
    return Segment((Note(70, 0, 1, 90, 1, 0), Note(45, 1, 1, 70, 2, 1),
                    Note(67, 2, 1, 95, 3, 2)), 4, track_roles=ROLES)


def context(source):
    builder = InferenceContextBuilder()
    builder.configure_inference(window_bars=4, max_steps=128)
    return builder.build(source, BarRange(1, 2))


@pytest.mark.parametrize('ppq', [101, 480, 960])
def test_local_merge_preserves_independent_events_and_reports_pedal_tails(tmp_path, ppq):
    source = fixture_source(tmp_path, ppq=ppq)
    visible = context(source)
    merger, validator = LocalMidiMerger(), LocalIntegrityValidator(IO)
    validator.check_source(source, visible)
    result = merger.merge(source, visible, replacement())
    validator.validate(source, result, visible)
    assert all(n.pitch != 62 for n in result.notes)  # original B->C tail removed
    assert next(n for n in result.notes if n.pitch == 61).start == 3
    assert next(n for n in result.notes if n.pitch == 61).start+next(n for n in result.notes if n.pitch == 61).duration == 4
    assert next(n for n in result.notes if n.pitch == 63).start+next(n for n in result.notes if n.pitch == 63).duration == 4
    assert [n for n in source.notes if n.pitch in (60, 64, 76, 80)] == [n for n in result.notes if n.pitch in (60, 64, 76, 80)]
    path = tmp_path/'out.mid'
    IO.write(result, path)
    restored = IO.read(path)
    validator.validate(source, restored, visible)
    report = validator.last_report
    assert report['passed'] and any(n['pitch'] == 67 for n in report['result_permitted_tails'])
    assert any(n['pitch'] == 79 for n in report['source_permitted_tails'])
    assert restored.source_data.tempo_map == source.source_data.tempo_map
    assert restored.bar_edges == source.bar_edges


def test_empty_replacement_and_incoming_sustain_policy(tmp_path):
    source = fixture_source(tmp_path)
    visible = context(source)
    merger, validator = LocalMidiMerger(), LocalIntegrityValidator(IO)
    empty = merger.merge(source, visible, Segment((), 4, track_roles=ROLES))
    validator.validate(source, empty, visible)
    assert not any(4 <= n.start < 8 for n in empty.notes)
    tied = Segment((Note(61, 0, 2, 32, 1, 0),), 4, ties_in=(NoteTie(61, 1, 0),), track_roles=ROLES)
    result = merger.merge(source, visible, tied)
    note = next(n for n in result.notes if n.pitch == 61)
    assert (note.start, note.duration, note.velocity) == (3, 3, 80)
    validator.validate(source, result, visible)


def test_pr_routing_and_boundary_identity_override(tmp_path):
    source = fixture_source(tmp_path)
    # A bass-range piano note crosses the incoming boundary.
    edited = replace(source, notes=source.notes+(Note(48, 3, 2, 100, 3, 2),))
    IO.write(edited, tmp_path/'bass.mid')
    source = IO.read(tmp_path/'bass.mid')
    visible = context(source)
    pr_roles = (TrackRole(0, 'MELODY'), TrackRole(1, 'BASS'), TrackRole(2, 'HARM'))
    tied = Segment((Note(48, 0, 1, 72, 1, 1), Note(50, 2, 1, 80, 1, 1), Note(64, 0, 1, 80, 2, 2)),
                   4, ties_in=(NoteTie(48, 1, 1),), track_roles=pr_roles)
    result = LocalMidiMerger().merge(source, visible, tied)
    assert next(n for n in result.notes if n.pitch == 48).track == 3
    assert next(n for n in result.notes if n.pitch == 50).track == 2
    assert any(n.pitch == 64 and n.track == 3 for n in result.notes)
    LocalIntegrityValidator(IO).validate(source, result, visible)


def test_validator_rejects_unrelated_note_or_event_changes(tmp_path):
    source = fixture_source(tmp_path)
    visible = context(source)
    result = LocalMidiMerger().merge(source, visible, replacement())
    validator = LocalIntegrityValidator(IO)
    bad = replace(result, notes=tuple(replace(n, velocity=30) if n.pitch == 64 else n for n in result.notes))
    with pytest.raises(PipelineError, match='Unrelated'):
        validator.validate(source, bad, visible)
    # Changing release velocity leaves the Note view identical but must still fail.
    tracks = list(result.source_data.tracks)
    track = list(tracks[1])
    binding = next(b for b in result.source_data.note_bindings if b.note.pitch == 64)
    event = track[binding.off_index]
    track[binding.off_index] = replace(event, data=tuple(event.message().copy(velocity=1).bytes()))
    tracks[1] = tuple(track)
    bad = replace(result, source_data=replace(result.source_data, tracks=tuple(tracks)))
    with pytest.raises(PipelineError, match='events|order'):
        validator.validate(source, bad, visible)
    bad = replace(result, notes=result.notes+(Note(90, 9, 1, 80, 1, 0),))
    with pytest.raises(PipelineError, match='outside B'):
        validator.validate(source, bad, visible)


def test_validator_rejects_controller_changes_and_unsupported_sounding(tmp_path):
    source = fixture_source(tmp_path)
    visible = context(source)
    result = LocalMidiMerger().merge(source, visible, replacement())
    tracks = tuple(tuple(replace(e, data=tuple(e.message().copy(value=0).bytes()))
                         if e.message().type == 'control_change' and e.message().value > 0 else e for e in tr)
                   for tr in source.source_data.tracks)
    bad = replace(result, source_data=replace(source.source_data, tracks=tracks))
    with pytest.raises(PipelineError, match='metadata|order'):
        LocalIntegrityValidator(IO).validate(source, bad, visible)
    source = fixture_source(tmp_path, extra_cc=66)
    with pytest.raises(PipelineError, match='CC66'):
        LocalIntegrityValidator(IO).check_source(source, context(source))


def test_context_uses_bounded_visible_window_and_explicit_roles(tmp_path):
    source = fixture_source(tmp_path, bars=80)
    builder = InferenceContextBuilder()
    builder.configure_inference(window_bars=4, max_steps=64)
    visible = builder.build(source, BarRange(30, 31))
    assert visible.window_end-visible.window_start == 16
    assert visible.start == 120 and visible.end == 124
    assert visible.track_roles == ROLES
    changed = replace(source, notes=source.notes+(Note(90, 121, 1, 80, 1, 0),))
    assert builder.build(changed, BarRange(30, 31)) == visible
    builder.configure_inference(window_bars=4, max_steps=8)
    with pytest.raises(PipelineError, match='max_len'):
        builder.build(source, BarRange(30, 31))
    names = ('', 'Voice', 'Accompaniment 1', 'Accompaniment 2')
    renamed = replace(source, source_data=replace(source.source_data, track_names=names))
    builder.configure_inference(window_bars=4, max_steps=64)
    with pytest.raises(PipelineError, match='source_roles'):
        builder.build(renamed, BarRange(1, 2))
    builder.configure_inference(source_roles={'MELODY': 1, 'BRIDGE': 2, 'PIANO': 3}, window_bars=4, max_steps=64)
    assert builder.build(renamed, BarRange(1, 2)).track_roles == ROLES


def test_humming_alignment_preserves_leading_silence_and_explicit_scaling(tmp_path):
    source = fixture_source(tmp_path)
    visible = context(source)
    hum = save_events(tmp_path/'hum.mid', [[(1, mido.Message('note_on', note=65, velocity=80)),
                                           (2, mido.Message('note_off', note=65)),
                                           (4, mido.MetaMessage('end_of_track'))]])
    aligner = LocalBeatHummingAligner()
    melody = aligner.align(hum, visible)
    assert melody.notes[0].start == 1 and melody.duration == 4
    assert aligner.align(hum, replace(visible, before=(), after=(), ties_before=(), ties_after=())) == melody
    longer = replace(hum, source_data=replace(hum.source_data, tracks=(hum.source_data.tracks[0][:-1]+
                          (replace(hum.source_data.tracks[0][-1], tick=8*480),),)))
    with pytest.raises(PipelineError, match='exceeds'):
        aligner.align(longer, visible)
    aligner.configure('fit-duration')
    fitted = aligner.align(longer, visible)
    assert fitted.notes[0].start == .5 and fitted.notes[0].duration == .5


def test_humming_rejects_polyphony(tmp_path):
    source = fixture_source(tmp_path)
    hum = save_events(tmp_path/'chord.mid', [[(0, mido.Message('note_on', note=60, velocity=80)),
                                             (0, mido.Message('note_on', note=64, velocity=80)),
                                             (1, mido.Message('note_off', note=60)),
                                             (1, mido.Message('note_off', note=64))]])
    with pytest.raises(PipelineError, match='monophonic'):
        LocalBeatHummingAligner().align(hum, context(source))


def inference_checkpoint(tmp_path, spec):
    """Test-only initialized weights, saved without any optimizer step or fitting."""
    pytest.importorskip('torch')
    from hum2edit.adapters.engine import TorchTrainingEngine
    from hum2edit.adapters.model import TorchInfillingModel
    from hum2edit.adapters.losses import Pop909Loss
    from hum2edit.adapters.checkpoints import TorchCheckpoints
    from hum2edit.domain import TrainingConfig, TrainingState
    options = {'window_bars': 4, 'network': {'dim': 16, 'layers': 1, 'heads': 2, 'max_len': 128},
               'optimization': {'total_steps': 1}}
    config = TrainingConfig(tmp_path, tmp_path/'unused-training-output', spec=spec, adapter_options=options)
    trainer = TorchTrainingEngine()
    trainer.initialize(config, TorchInfillingModel(), Pop909Loss())
    path = tmp_path/'test-only-initialized.pt'
    TorchCheckpoints().save(path, trainer, config, TrainingState())
    assert trainer.step == 0
    return path


@pytest.mark.parametrize('kind', ['pr', 'roll'])
def test_real_cli_inference_and_report_without_training(tmp_path, capsys, kind):
    from dataclasses import asdict
    from hum2edit.adapters.tokenizer import PR_SPEC, ROLL_SPEC
    from hum2edit.cli import main
    spec = PR_SPEC if kind == 'pr' else ROLL_SPEC
    checkpoint = inference_checkpoint(tmp_path, spec)
    source = fixture_source(tmp_path)
    hum = tmp_path/'hum.mid'
    save_events(hum, [[(1, mido.Message('note_on', note=65, velocity=80)),
                       (2, mido.Message('note_off', note=65)), (4, mido.MetaMessage('end_of_track'))]])
    config = tmp_path/'inference.json'
    config.write_text(json.dumps({'model': asdict(spec), 'training': {
        'data_root': str(tmp_path/'absent-dataset'), 'output_dir': str(tmp_path/'no-training'),
        'adapter_options': {'inference': {'humming_alignment': 'beats'}}}}))
    output = tmp_path/'result.mid'
    argv = ['infer', '--factory', 'hum2edit.adapters.factory:build_runtime', '--config', str(config),
            '--source', str(tmp_path/'source.mid'), '--humming', str(hum), '--checkpoint', str(checkpoint),
            '--start-bar', '1', '--end-bar', '2', '--output', str(output)]
    assert main(argv) == 0
    report = json.loads(output.with_suffix('.mid.report.json').read_text())
    assert report['memory_integrity']['passed'] and report['serialized_integrity']['passed']
    assert report['alignment']['leading_silence_beats'] == 1
    assert IO.read(output).source_data.tempo_map == source.source_data.tempo_map
    assert not (tmp_path/'no-training').exists()
    assert main(argv) == 2  # never overwrite a result or its audit


def test_real_api_inference_reports_boundary_changes(tmp_path):
    pytest.importorskip('fastapi')
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pipeline_api import create_router
    from hum2edit.adapters.factory import build_runtime
    from hum2edit.adapters.tokenizer import PR_SPEC
    checkpoint = inference_checkpoint(tmp_path, PR_SPEC)
    fixture_source(tmp_path)
    hum = tmp_path/'hum.mid'
    save_events(hum, [[(0, mido.Message('note_on', note=65, velocity=80)),
                       (2, mido.Message('note_off', note=65))]])
    app = FastAPI()
    app.include_router(create_router(build_runtime, checkpoint))
    files = {'source_midi': ('source.mid', (tmp_path/'source.mid').read_bytes(), 'audio/midi'),
             'humming_midi': ('humming.mid', hum.read_bytes(), 'audio/midi')}
    with TestClient(app) as client:
        assert client.get('/api/pipeline/status').json()['configured']
        response = client.post('/api/generate', data={'start_bar': 1, 'end_bar': 2}, files=files)
    assert response.status_code == 200, response.text if response.status_code != 200 else ''
    assert response.content.startswith(b'MThd')
    assert int(response.headers['X-Hum2Edit-Affected-Notes']) > 0
    assert response.headers['X-Hum2Edit-Boundary-Policy'].endswith('-v1')


def test_same_pitch_overlaps_are_preserved_but_ambiguous_incoming_ties_rejected(tmp_path):
    source = fixture_source(tmp_path)
    added = (Note(55, .25, 1, 80, 2, 1), Note(55, .5, 1, 90, 2, 1))
    IO.write(replace(source, notes=source.notes+added), tmp_path/'overlap.mid')
    source = IO.read(tmp_path/'overlap.mid')
    visible = context(source)
    result = LocalMidiMerger().merge(source, visible, replacement())
    LocalIntegrityValidator(IO).validate(source, result, visible)
    assert len([n for n in result.notes if n.pitch == 55]) == 2
    IO.write(replace(source, notes=source.notes+(Note(61, 3.5, 2, 90, 1, 0),)), tmp_path/'ambiguous.mid')
    ambiguous = IO.read(tmp_path/'ambiguous.mid')
    tied = Segment((Note(61, 0, 1, 80, 1, 0),), 4, ties_in=(NoteTie(61, 1, 0),), track_roles=ROLES)
    with pytest.raises(PipelineError, match='ambiguous'):
        LocalMidiMerger().merge(ambiguous, context(ambiguous), tied)


def test_invalid_role_mapping_and_multichannel_role_fail_clearly(tmp_path):
    source = fixture_source(tmp_path)
    with pytest.raises(PipelineError, match='pr_routes'):
        LocalMidiMerger().configure(['MELODY', 'BASS', 'HARM'])
    builder = InferenceContextBuilder()
    builder.configure_inference(source_roles=['MELODY', 'BRIDGE', 'PIANO'])
    with pytest.raises(PipelineError, match='source_roles'):
        builder.build(source, BarRange(1, 2))
    builder.configure_inference()
    with pytest.raises(PipelineError, match='multiple channels'):
        builder.build(replace(source, notes=source.notes+(Note(90, 4.5, 1, 80, 1, 3),)), BarRange(1, 2))


def test_cc121_releases_pedal_voices_across_tracks_without_stopping_held_keys(tmp_path):
    from hum2edit.adapters.sounding import note_key, sounding_spans

    source = save_events(tmp_path/'reset.mid', [
        [(0, mido.Message('control_change', channel=0, control=64, value=127)),
         (3, mido.Message('control_change', channel=0, control=121, value=0)),
         (5, mido.Message('control_change', channel=1, control=121, value=0))],
        [(0, mido.Message('note_on', channel=0, note=60, velocity=80)),
         (1, mido.Message('note_off', channel=0, note=60)),
         (0, mido.Message('note_on', channel=0, note=62, velocity=80)),
         (4, mido.Message('note_off', channel=0, note=62)),
         (4.5, mido.Message('note_on', channel=0, note=64, velocity=80)),
         (5, mido.Message('note_off', channel=0, note=64))],
        [(0, mido.Message('control_change', channel=1, control=64, value=127)),
         (0, mido.Message('note_on', channel=1, note=67, velocity=80)),
         (1, mido.Message('note_off', channel=1, note=67))],
    ])
    spans = sounding_spans(source.source_data)
    ends = {note.pitch: spans[note_key(note, 480)] for note in source.notes}
    assert ends == {60: [3*480], 62: [4*480], 64: [5*480], 67: [5*480]}


def test_cc121_survives_local_merge_and_serialized_integrity_validation(tmp_path):
    source = fixture_source(tmp_path, extra_cc=121)
    visible = context(source)
    validator = LocalIntegrityValidator(IO)
    validator.check_source(source, visible)
    result = LocalMidiMerger().merge(source, visible, replacement())
    validator.validate(source, result, visible)
    output = tmp_path/'cc121-result.mid'
    IO.write(result, output)
    restored = IO.read(output)
    validator.validate(source, restored, visible)
    reset_events = lambda snapshot: [
        (track, event.tick, event.data) for track, events in enumerate(snapshot.tracks)
        for event in events if event.message().type == 'control_change'
        and event.message().control == 121
    ]
    assert reset_events(source.source_data)
    assert reset_events(restored.source_data) == reset_events(source.source_data)
    assert validator.last_report['passed']
