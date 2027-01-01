from dataclasses import replace

import mido
import pytest

from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.domain import (ChordCondition, ChordSpan, MidiDocument, MusicContext,
                             Note, PipelineError)


def save(tmp_path, tracks, *, ppq=480, kind=1):
    mid = mido.MidiFile(type=kind, ticks_per_beat=ppq)
    mid.tracks.extend(mido.MidiTrack(track) for track in tracks)
    path = tmp_path/'source.mid'
    mid.save(path)
    return path


def event_view(path):
    mid = mido.MidiFile(path)
    view = []
    for track in mid.tracks:
        tick, events = 0, []
        for msg in track:
            tick += msg.time
            events.append((tick, msg.dict() | {'time': 0}))
        view.append(events)
    return mid.type, mid.ticks_per_beat, view


def test_multichannel_notes_and_events_roundtrip(tmp_path):
    path = save(tmp_path, [[
        mido.MetaMessage('track_name', name='PIANO'),
        mido.MetaMessage('set_tempo', tempo=500000),
        mido.MetaMessage('lyrics', text='test'),
        mido.MetaMessage('sequencer_specific', data=(1,2,3)),
        mido.Message('sysex', data=(1,2,3)),
        mido.Message('program_change', channel=0, program=10),
        mido.Message('control_change', channel=0, control=64, value=127),
        mido.Message('pitchwheel', channel=1, pitch=123),
        mido.Message('note_on', channel=0, note=60, velocity=80),
        mido.Message('note_on', channel=1, note=60, velocity=90, time=120),
        mido.Message('note_on', channel=1, note=60, velocity=0, time=120),
        mido.Message('note_off', channel=0, note=60, velocity=40, time=240),
        mido.Message('control_change', channel=0, control=64, value=0, time=240),
        mido.MetaMessage('end_of_track', time=120),
    ]])
    adapter = MidoMidiIO()
    document = adapter.read(path)
    assert [(n.channel,n.start,n.duration) for n in document.notes] == [(0,0,1),(1,.25,.25)]
    assert document.source_data.track_names == ('PIANO',)
    out = tmp_path/'out.mid'
    adapter.write(document,out)
    assert event_view(out) == event_view(path)
    assert adapter.read(out).notes == document.notes


def test_tempo_map_in_other_track_and_second_conversion(tmp_path):
    path = save(tmp_path, [[
        mido.MetaMessage('set_tempo', tempo=500000),
        mido.MetaMessage('set_tempo', tempo=1000000,time=480),
    ], [mido.Message('note_on',note=64,velocity=80),
        mido.Message('note_off',note=64,time=960)]])
    doc = MidoMidiIO().read(path)
    assert doc.notes[0].duration == 2
    source = doc.source_data
    for beat, seconds in [(0,0),(.5,.25),(1,.5),(2,1.5),(3,2.5)]:
        assert source.beat_to_seconds(beat) == pytest.approx(seconds)
        assert source.seconds_to_beat(seconds) == pytest.approx(beat)
    assert doc.bar_edges == (0,4)


def test_meter_changes_and_trailing_silence(tmp_path):
    path = save(tmp_path, [[
        mido.MetaMessage('time_signature',numerator=3,denominator=4),
        mido.MetaMessage('time_signature',numerator=3,denominator=4,time=480),
        mido.MetaMessage('time_signature',numerator=6,denominator=8,time=2400),
        mido.MetaMessage('end_of_track',time=2880),
    ]])
    doc = MidoMidiIO().read(path)
    assert doc.bar_edges == (0,3,6,9,12)
    assert len(doc.source_data.meter_map) == 2


def test_midbar_meter_change_is_explicit_partial_bar(tmp_path):
    path = save(tmp_path, [[mido.MetaMessage('time_signature',numerator=3,denominator=4,time=960),
                            mido.MetaMessage('end_of_track',time=1440)]])
    assert MidoMidiIO().read(path).bar_edges == (0,2,5)


def test_edit_only_replaces_changed_note_events(tmp_path):
    path = save(tmp_path, [[
        mido.Message('note_on',note=60,velocity=80),
        mido.Message('note_off',note=60,velocity=20,time=480),
        mido.Message('program_change',program=40),
        mido.Message('note_on',note=65,velocity=90),
        mido.Message('note_off',note=65,velocity=30,time=480),
        mido.MetaMessage('text',text='keep',time=120),
    ]])
    adapter = MidoMidiIO(); doc = adapter.read(path)
    edited = replace(doc,notes=(replace(doc.notes[0],pitch=62),doc.notes[1]))
    out = tmp_path/'edit.mid'; adapter.write(edited,out)
    reread = adapter.read(out)
    assert [n.pitch for n in reread.notes] == [62,65]
    # Original second note and its release velocity/order survive, as does text.
    before = event_view(path)[2][0]; after = event_view(out)[2][0]
    assert [e for e in before if e[0]>=480 and e[1].get('note')!=60] == [e for e in after if e[0]>=480 and e[1].get('note')!=62]


def test_new_document_multiple_tracks_and_reattack(tmp_path):
    notes = (Note(60,0,1,80),Note(60,1,1,90),Note(64,0,2,70,track=1,channel=2))
    adapter = MidoMidiIO(); path = tmp_path/'new.mid'
    adapter.write(MidiDocument(notes,(0,4)),path)
    out = adapter.read(path)
    assert set(out.notes) == set(notes)
    assert event_view(path)[0] == 1


@pytest.mark.parametrize('messages,match', [
    ([mido.Message('note_off',note=60)],'Unmatched'),
    ([mido.Message('note_on',note=60,velocity=80)],'Unclosed'),
    ([mido.Message('note_on',note=60,velocity=80),mido.Message('note_off',note=60)],'Nonpositive'),
    ([mido.Message('note_on',note=60,velocity=80),mido.Message('note_on',note=60,velocity=90,time=10)],'overlapping'),
    ([mido.MetaMessage('set_tempo',tempo=500000),mido.MetaMessage('set_tempo',tempo=600000)],'Conflicting'),
    ([mido.MetaMessage('set_tempo',tempo=0)],'positive'),
])
def test_reject_ambiguous_or_invalid_events(tmp_path,messages,match):
    path = save(tmp_path,[messages])
    with pytest.raises(PipelineError,match=match):
        MidoMidiIO().read(path)


@pytest.mark.parametrize('kind,ppq', [(2,480),(1,-6360)])
def test_reject_unsupported_timing(tmp_path,kind,ppq):
    path = save(tmp_path,[[]],kind=kind,ppq=ppq)
    with pytest.raises(PipelineError,match='PPQ'):
        MidoMidiIO().read(path)


def test_empty_type_zero_and_default_tempo(tmp_path):
    path = save(tmp_path,[[]],kind=0)
    adapter = MidoMidiIO(); doc = adapter.read(path)
    assert doc.notes == () and doc.bar_edges == (0,4)
    assert doc.source_data.beat_to_seconds(2) == 1
    out = tmp_path/'empty.mid'; adapter.write(doc,out)
    assert event_view(out) == event_view(path)


def test_write_rejects_unknown_metadata_and_too_short_notes(tmp_path):
    adapter = MidoMidiIO()
    with pytest.raises(PipelineError,match='source_data'):
        adapter.write(MidiDocument((),(0,4),source_data=object()),tmp_path/'bad.mid')
    with pytest.raises(PipelineError,match='zero'):
        adapter.write(MidiDocument((Note(60,0,.0001,80),),(0,4)),tmp_path/'short.mid')


def test_missing_or_corrupt_midi_reports_pipeline_error(tmp_path):
    with pytest.raises(PipelineError,match='Cannot read MIDI'):
        MidoMidiIO().read(tmp_path/'missing.mid')
    path = tmp_path/'bad.mid'; path.write_bytes(b'not MIDI')
    with pytest.raises(PipelineError,match='Cannot read MIDI'):
        MidoMidiIO().read(path)


def test_chord_interface_disabled_and_annotations_not_auto_enabled():
    chord = ChordSpan(4,8,0,'maj',0,'maj')
    document = MidiDocument((),(0,4,8),chord_annotations=(chord,))
    context = MusicContext((),(),4,8)
    assert document.chord_annotations == (chord,)
    assert context.chord_condition == ChordCondition()
    enabled = replace(context,chord_condition=ChordCondition((chord,),'rel','user'))
    assert enabled.chord_condition.spans == (chord,)
    with pytest.raises(ValueError,match='source'):
        ChordCondition((chord,),'abs','dataset_annotation')
    with pytest.raises(ValueError,match='Disabled'):
        ChordCondition((chord,))
    with pytest.raises(ValueError,match='tonic'):
        ChordCondition((ChordSpan(4,8,0,'maj'),),'rel','visible_context')
    with pytest.raises(ValueError,match='non-overlapping'):
        ChordCondition((chord,chord),'abs','user')


def test_annotations_survive_note_only_edit_in_memory():
    chord = ChordSpan(0,4,None,'N')
    doc = MidiDocument((Note(60,0,1,80),),(0,4),chord_annotations=(chord,))
    assert replace(doc,notes=()).chord_annotations == (chord,)


def test_score_document_writes_named_empty_roles(tmp_path):
    from hum2edit.domain import TrackRole
    doc=MidiDocument((Note(60,0,1,80,track=1),),(0,4),
                     track_roles=(TrackRole(1,'MELODY'),TrackRole(2,'BRIDGE'),TrackRole(3,'PIANO')))
    path=tmp_path/'score.mid';io=MidoMidiIO();io.write(doc,path)
    assert io.read(path).source_data.track_names==('', 'MELODY','BRIDGE','PIANO')
