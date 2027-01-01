"""Real-checkpoint HTTP checks; explicitly run this removable experiment's suite."""
from collections import Counter
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import mido
import numpy as np
import pytest

from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.domain import MidiDocument, Note, TrackRole
from hum2edit.temp_v5a3 import bridge
from hum2edit.temp_v5a3.server import create_app


def midi_bytes(tmp_path, *, hidden_pitch=64, meter=(4, 4), hum=False):
    path = tmp_path / ('hum.mid' if hum else 'source.mid')
    if hum:
        # Leading/trailing silence plus a rest between notes exercises free fitting.
        notes = (Note(62, 0.5, 1, 90), Note(65, 2, 1, 90), Note(67, 3, 2, 90))
        roles = (TrackRole(0, 'MELODY'),)
    else:
        notes = tuple(Note(hidden_pitch if 8 <= beat < 16 else 60 + beat % 5,
                           beat, 0.75, 90, 0, 0) for beat in range(32))
        notes += tuple(Note(48, beat, 1, 80, 1, 1) for beat in range(0, 32, 2))
        notes += tuple(Note(72, beat, 1, 70, 2, 2) for beat in range(0, 32, 4))
        # Incoming and outgoing notes exercise the boundary replacement policy.
        notes += (Note(79, 7.5, 1.5, 75, 2, 2), Note(77, 15.5, 1.5, 75, 2, 2))
        roles = tuple(TrackRole(i, r) for i, r in enumerate(('MELODY', 'BRIDGE', 'PIANO')))
    MidoMidiIO().write(MidiDocument(notes, (0., 32.), track_roles=roles), path)
    mid = mido.MidiFile(path)
    mid.tracks[0].insert(0, mido.MetaMessage('time_signature', numerator=meter[0], denominator=meter[1]))
    mid.tracks[0].insert(0, mido.MetaMessage('set_tempo', tempo=600000))
    mid.tracks[0].insert(0, mido.Message('program_change', program=10, channel=0))
    mid.tracks[0].insert(0, mido.Message('control_change', control=7, value=90, channel=0))
    mid.save(path)
    return path.read_bytes()


@pytest.fixture(scope='module')
def client():
    checkpoint = Path(__file__).with_name('v5a3_cl_best.pt')
    if not checkpoint.is_file():
        pytest.skip('Local V5A3 checkpoint is required')
    transcriber = SimpleNamespace(model=None, model_name='harmonic_cqt', error='test: not loaded', load=lambda: None)
    with TestClient(create_app(checkpoint, device='cpu', transcriber=transcriber)) as client:
        yield client


def post(client, source, hum, start=2, end=4, seed=0):
    return client.post('/api/generate', files={
        'source_midi': ('source.mid', source, 'audio/midi'),
        'humming_midi': ('hum.mid', hum, 'audio/midi'),
    }, data={'start_bar': start, 'end_bar': end, 'seed': seed})


def test_real_checkpoint_nochord_and_no_hidden_target_leak(client, tmp_path, monkeypatch):
    assert client.get('/api/pipeline/status').json()['configured']
    assert client.get('/api/pipeline/status').json()['architecture'] == 'V5A3'
    calls = []
    original_pack, original_infill = bridge.pack_hum, bridge.infill

    def checked_pack(*args, **kwargs):
        assert np.count_nonzero(args[7]) == 0  # k* cannot read chords
        assert np.all(args[4][args[5]:args[6]] == 130)  # no clean melody B
        return original_pack(*args, **kwargs)

    def checked_infill(model, batch, **kwargs):
        assert kwargs['chord_on'] is False and kwargs['hum_on'] is True
        assert batch['chord'].count_nonzero().item() == 0
        calls.append(batch['x'].cpu().numpy().copy())
        return original_infill(model, batch, **kwargs)

    monkeypatch.setattr(bridge, 'pack_hum', checked_pack)
    monkeypatch.setattr(bridge, 'infill', checked_infill)
    humming = midi_bytes(tmp_path, hum=True)
    source = midi_bytes(tmp_path)
    result = post(client, source, humming)
    assert result.status_code == 200, result.text
    assert result.headers['x-hum2edit-model'] == 'V5A3'
    assert result.headers['x-hum2edit-chord-on'] == 'false'
    second = post(client, midi_bytes(tmp_path, hidden_pitch=81), humming)
    assert second.status_code == 200, second.text
    assert np.array_equal(calls[0], calls[1])
    io = MidoMidiIO(note_overlap='fifo', global_conflicts='last')
    original = io._read(mido.MidiFile(file=BytesIO(source)))
    generated = io._read(mido.MidiFile(file=BytesIO(result.content)))
    changed = io._read(mido.MidiFile(file=BytesIO(second.content)))
    within = lambda doc: Counter(n for n in doc.notes if 8 <= n.start < 16)
    assert within(generated) == within(changed)
    assert within(generated) != within(original)
    assert len(within(generated)) > 0
    outside = Counter(n for n in original.notes if n.start + n.duration <= 8 or n.start >= 16)
    assert not (outside - Counter(generated.notes))
    # A note entering B keeps its left fragment; its original right tail is replaced.
    assert Note(79, 7.5, 0.5, 75, 2, 2) in generated.notes
    assert Note(77, 15.5, 1.5, 75, 2, 2) not in generated.notes
    meta = lambda doc: [[(e.tick, e.data) for e in tr if e.message().type not in
                        ('note_on', 'note_off', 'end_of_track')] for tr in doc.source_data.tracks]
    assert meta(generated) == meta(original)


@pytest.mark.parametrize('start,end', [(0, 2), (6, 8)])
def test_generation_at_file_edges(client, tmp_path, start, end):
    result = post(client, midi_bytes(tmp_path), midi_bytes(tmp_path, hum=True), start, end)
    assert result.status_code == 200, result.text


@pytest.mark.parametrize('start,end,seed', [(4, 2, 0), (0, 9, 0), (2, 4, -1)])
def test_invalid_ranges_and_seed(client, tmp_path, start, end, seed):
    response = post(client, midi_bytes(tmp_path), midi_bytes(tmp_path, hum=True), start, end, seed)
    assert response.status_code == 422


def test_unsupported_meter_and_bad_upload(client, tmp_path):
    hum = midi_bytes(tmp_path, hum=True)
    assert post(client, midi_bytes(tmp_path, meter=(3, 4)), hum).status_code == 422
    assert post(client, b'not-midi', hum).status_code == 400


def test_free_humming_trims_silence_and_keeps_internal_rest():
    notes = (Note(60, 1, 1, 80), Note(64, 3, 1, 80))
    doc = MidiDocument(notes, (0., 8.))
    pitch, onset = bridge.humming_bins(doc, 8, 4, 'free')
    shifted = replace(doc, notes=tuple(replace(n, start=n.start + 10) for n in notes))
    pitch2, onset2 = bridge.humming_bins(shifted, 8, 4, 'free')
    np.testing.assert_equal(pitch, pitch2)
    np.testing.assert_equal(onset, onset2)
    assert np.isnan(pitch).any() and np.isfinite(pitch[[0, -1]]).all()
