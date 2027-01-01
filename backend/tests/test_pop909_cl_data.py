import csv
from dataclasses import replace

import mido
import pytest

from hum2edit.adapters.datasets_cl import Pop909CLDataModule, load_cl_song
from hum2edit.domain import PipelineError, TrainingConfig
from test_pop909_data import make_song


def cl_release(root, count=12, ppq=480):
    root.mkdir()
    rows = []
    for sid in range(1, count+1):
        folder = make_song(root, sid)
        mid = mido.MidiFile(folder/f'{sid:03}.mid')
        mid.tracks[0].append(mido.MetaMessage('time_signature', numerator=4, denominator=4))
        chords = mido.MidiTrack()
        chords.append(mido.MetaMessage('track_name', name='CHORDS'))
        chords.append(mido.Message('note_on', note=20, velocity=80))
        chords.append(mido.Message('note_off', note=20, time=480*120))
        mid.tracks.append(chords)
        for track in mid.tracks:
            for msg in track:
                msg.time = msg.time*ppq//480
        mid.ticks_per_beat = ppq
        mid.save(root/f'{sid:03}.mid')
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
        rows.append(dict(piece_id=f'{sid:03}', status='released', flags='', initial_meter='4/4', ppq=ppq))
    write_metadata(root, rows)
    return rows


def write_metadata(root, rows):
    with (root/'metadata.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_cl_prepare_sampling_and_chord_isolation(tmp_path):
    root = tmp_path/'POP909_processed'
    rows = cl_release(root)
    rows[0]['flags'] = 'approximate meter change'
    rows.append(dict(rows[0], piece_id='553', status='missing', flags=''))
    write_metadata(root, rows)
    config = TrainingConfig(root, tmp_path/'out')
    data = Pop909CLDataModule()
    splits = data.prepare(config)
    assert sum(len(getattr(splits, s)) for s in ('train', 'validation', 'test')) == 11
    assert {r['song_id'] for r in data.summary['excluded']} == {'001', '553'}
    assert data.manifest['version'] == 'pop909-cl-notes-v1'
    samples = list(data.examples('validation', 1, 7))
    assert samples == list(data.examples('validation', 99, 999))
    for sample in samples:
        assert sample.sample_id.startswith('pop909-cl:')
        assert sample.source == 'pop909'
        assert not sample.context.chord_condition.spans
        assert all(n.pitch != 20 for n in sample.context.before+sample.context.after+sample.target.notes)
    doc = load_cl_song(root/'002.mid').document
    assert doc.source_data is None and not doc.chord_annotations
    assert doc.bar_edges[-1] < 120  # CHORDS tail must not extend score windows.
    assert len(next(data.batches('train', 1, 7)).payload) == 8
    # Cached songs still verify sources on every traversal.
    with (root/'metadata.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(PipelineError, match='changed'):
        list(data.examples('validation'))


def test_cl_meter_changes_split_runs_and_keep_weak_start(tmp_path):
    root = tmp_path/'processed'
    cl_release(root, count=1, ppq=960)
    path = root/'001.mid'
    mid = mido.MidiFile(path)
    mid.tracks[0].extend([
        mido.MetaMessage('time_signature', numerator=3, denominator=4, time=16*960),
        mido.MetaMessage('time_signature', numerator=4, denominator=4, time=3*960),
    ])
    mid.save(path)
    song = load_cl_song(path)
    assert song.segments[0] == (0, 4)
    assert song.segments[1][0] == 5
    assert song.document.bar_edges[4:6] == (16, 19)
    assert min(n.start for n in song.document.notes) == .25
    assert song.document.bar_edges[0] == 0


def test_cl_rejects_missing_meter_and_unknown_note_track(tmp_path):
    root = tmp_path/'processed'
    cl_release(root, count=1)
    path = root/'001.mid'
    mid = mido.MidiFile(path)
    mid.tracks[-1][0].name = 'UNEXPECTED'
    mid.save(path)
    with pytest.raises(PipelineError, match='Unrecognized'):
        load_cl_song(path)
    mid.tracks[-1][0].name = 'CHORDS'
    mid.tracks[0] = mido.MidiTrack(x for x in mid.tracks[0] if x.type != 'time_signature')
    mid.save(path)
    with pytest.raises(PipelineError, match='explicit initial'):
        load_cl_song(path)


def test_cl_rejects_stale_or_original_split_ledger(tmp_path):
    root = tmp_path/'processed'
    rows = cl_release(root)
    config = TrainingConfig(root, tmp_path/'out')
    data = Pop909CLDataModule()
    data.prepare(config)
    ledger = tmp_path/'splits.json'
    ledger.write_text('{"version": "pop909-notes-v3"}')
    with pytest.raises(PipelineError, match='ledger'):
        data.prepare(replace(config, adapter_options={'split_manifest': ledger}))
    rows[0]['ppq'] = 960
    write_metadata(root, rows)
    with pytest.raises(PipelineError, match='stale'):
        data.prepare(config)


def test_cl_metadata_mismatch_and_missing_midi_are_excluded(tmp_path):
    root = tmp_path/'processed'
    rows = cl_release(root)
    rows[0]['ppq'] = 960
    (root/'002.mid').unlink()
    write_metadata(root, rows)
    data = Pop909CLDataModule()
    data.prepare(TrainingConfig(root, tmp_path/'out'))
    excluded = {r['song_id']: r['reason'] for r in data.summary['excluded']}
    assert 'disagree' in excluded['001']
    assert 'missing' in excluded['002']
