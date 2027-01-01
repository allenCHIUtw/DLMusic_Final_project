from dataclasses import replace
import json

import mido
import pytest

from hum2edit.adapters.context import BeatContextBuilder, TrackMelodyExtractor
from hum2edit.adapters.datasets import Pop909DataModule, load_song
from hum2edit.adapters.midi import MidoMidiIO
from hum2edit.domain import (BarRange, ChordSpan, MidiDocument, Note, PipelineError,
                             TrackRole, TrainingConfig)


def make_song(root, sid, bars=24):
    folder=root/f'{sid:03}';folder.mkdir(parents=True)
    mid=mido.MidiFile(type=1,ticks_per_beat=480)
    meta=mido.MidiTrack();mid.tracks.append(meta)
    meta.append(mido.MetaMessage('set_tempo',tempo=500000))
    for role in ('MELODY','BRIDGE','PIANO'):
        tr=mido.MidiTrack();mid.tracks.append(tr)
        tr.append(mido.MetaMessage('track_name',name=role));events=[]
        for bar in range(bars):
            start=bar*4+.25
            pitch=60+(bar*(sid+1)+bar*bar)%12 if role=='MELODY' else (40 if role=='BRIDGE' else 76)
            events.extend([(round(start*480),True,pitch),(round((start+.5)*480),False,pitch)])
        prev=0
        for t,on,pitch in sorted(events):
            tr.append(mido.Message('note_on' if on else 'note_off',note=pitch,
                                   velocity=80 if on else 0,time=t-prev));prev=t
    mid.save(folder/f'{sid:03}.mid')
    (folder/'beat_midi.txt').write_text(''.join(f'{i*.5} 1 {int(i%4==0)}\n' for i in range(bars*4+1)))
    (folder/'chord_midi.txt').write_text(f'0 {bars*2} C:maj\n')
    (folder/'key_audio.txt').write_text(f'0 {bars*2} C:maj\n')
    return folder


@pytest.fixture
def dataset(tmp_path):
    root=tmp_path/'POP909'
    for sid in range(1,13):
        make_song(root,sid)
    return TrainingConfig(root,tmp_path/'run',adapter_options={'batch_size':3})


def test_context_clips_crossing_notes_and_keeps_target_private():
    notes=(Note(60,1,10,80,track=1),Note(64,5,1,70,track=1),Note(67,8,1,60,track=1))
    source=MidiDocument(notes,(0,4,8,12),chord_annotations=(ChordSpan(4,8,0,'maj'),),
                        track_roles=(TrackRole(1,'MELODY'),))
    builder=BeatContextBuilder();gap=BarRange(1,2)
    context=builder.build(source,gap);target=builder.target(source,gap)
    assert [(n.pitch,n.start,n.duration) for n in context.before]==[(60,1,3)]
    assert [(n.pitch,n.start,n.duration) for n in context.after]==[(60,8,3),(67,8,1)]
    assert [(n.pitch,n.start,n.duration) for n in target.notes]==[(60,0,4),(64,1,1)]
    assert [t.pitch for t in target.ties_in]==[60]
    assert [t.pitch for t in target.ties_out]==[60]
    assert context.ties_before==target.ties_in and context.ties_after==target.ties_out
    assert context.chord_condition.encoding=='none'
    changed=replace(source,notes=(notes[0],replace(notes[1],pitch=80),notes[2]))
    assert builder.build(changed,gap)==context
    assert TrackMelodyExtractor().extract(target).notes==target.notes


def test_window_outer_ties_keep_visible_note_from_becoming_false_onset():
    source=MidiDocument((Note(60,0,20,80),),(4,8,12,16))
    context=BeatContextBuilder().build(source,BarRange(1,2))
    assert context.before[0].start==4 and context.after[0].start==12
    assert context.window_ties_in and context.window_ties_out
    with pytest.raises(PipelineError,match='exceeds'):
        BeatContextBuilder().build(source,BarRange(0,4))


def test_prepare_batches_and_fixed_evaluation(dataset):
    data=Pop909DataModule();splits=data.prepare(dataset);splits.validate()
    assert sum(len(getattr(splits,k)) for k in ('train','validation','test'))==12
    batch=next(data.batches('train',1,7))
    assert batch.weight==len(batch.payload)==3
    for sample in batch.payload:
        assert sample.context.end-sample.context.start in (8,16)
        assert sample.sample_id and sample.song_id and sample.group_id
        assert sample.target.track_roles and sample.context.chord_condition.encoding=='none'
        assert all(n.start+n.duration<=sample.context.start+1e-8 for n in sample.context.before)
        assert all(n.start>=sample.context.end-1e-8 for n in sample.context.after)
    first=list(data.examples('validation',epoch=1,seed=1))
    assert first==list(data.examples('validation',epoch=99,seed=999))
    assert list(data.examples('train',1,7))==list(data.examples('train',1,7))
    assert [s.sample_id for s in data.examples('train',1,7)]!=[s.sample_id for s in data.examples('train',2,7)]
    other=Pop909DataModule();assert other.prepare(replace(dataset,seed=999))==splits
    assert data.manifest==other.manifest


def test_source_change_and_seed_change_refuse_stale_manifest(dataset):
    data=Pop909DataModule();data.prepare(dataset)
    with pytest.raises(PipelineError,match='stale'):
        data.prepare(replace(dataset,adapter_options={'split_seed':2}))
    (dataset.data_root/'001'/'key_audio.txt').write_text('0 48 D:maj\n')
    with pytest.raises(PipelineError,match='stale'):
        data.prepare(dataset)


def test_song_cache_reuses_parsed_scores_across_epochs_and_is_instance_local(dataset, monkeypatch):
    import hum2edit.adapters.datasets as module
    large=Pop909DataModule();large.prepare(dataset)
    calls=[]
    original=module.load_song
    def counted(folder, midi=None):
        calls.append(folder.name)
        return original(folder, midi)
    monkeypatch.setattr(module, 'load_song', counted)
    first=list(large.examples('train',1,7))
    count=len(calls)
    assert count==len({s.song_id for s in first})
    other=Pop909DataModule()
    other.prepare(replace(dataset, adapter_options={'song_cache_size':1}))
    assert len(calls)==count
    assert first==list(large.examples('train',1,7))
    list(large.examples('train',2,7))
    assert len(calls)==count  # another instance's prepare did not evict this one
    assert first==list(other.examples('train',1,7))
    assert len(calls)>count  # tiny cache produces identical samples with more reads
    large.prepare(dataset)
    list(large.examples('train',1,7))
    assert large._song.cache_info().misses==count  # prepare resets its own cache


def test_cached_song_source_changes_are_detected_on_next_traversal(dataset):
    data=Pop909DataModule();data.prepare(dataset)
    sample=next(data.examples('train',1,7))
    path=dataset.data_root/sample.song_id/'key_audio.txt'
    path.write_text('0 48 D:maj\n')
    with pytest.raises(PipelineError,match='Song changed'):
        next(data.examples('train',1,7))


@pytest.mark.parametrize('size', [0, -1, True, 1.5])
def test_invalid_song_cache_size(dataset,size):
    with pytest.raises(PipelineError,match='song_cache_size'):
        Pop909DataModule().prepare(replace(dataset,adapter_options={'song_cache_size':size}))


def test_versions_and_duplicate_melodies_are_grouped(dataset):
    root=dataset.data_root
    version=root/'002'/'versions';version.mkdir()
    (version/'002-v1.mid').write_bytes((root/'001'/'001.mid').read_bytes())
    data=Pop909DataModule();data.prepare(dataset)
    a,b=data.records['001'],data.records['002']
    assert a['group_id']==b['group_id'] and a['split']==b['split']
    assert b['versions']==['versions/002-v1.mid']


def test_tampered_manifest_group_leak_rejected(dataset):
    data=Pop909DataModule();data.prepare(dataset)
    manifest=data.manifest
    a=next(r for r in manifest['records'] if r['split']=='train')
    b=next(r for r in manifest['records'] if r['split']=='test')
    b['group_id']=a['group_id']
    data.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(PipelineError,match='crosses'):
        data.prepare(dataset)


def test_invalid_song_excluded_with_reason_and_no_empty_batches(dataset):
    (dataset.data_root/'001'/'001.mid').write_bytes(b'bad MIDI')
    data=Pop909DataModule();data.prepare(dataset)
    row=next(r for r in data.manifest['records'] if r['song_id']=='001')
    assert row['status']=='excluded' and row['reason']
    batches=list(data.batches('validation',0,0))
    assert all(0<b.weight<=3 for b in batches)
    assert sum(b.weight for b in batches)==len(data.windows['validation'])


def test_pop909_annotation_timing_not_midi_meter(dataset):
    folder=dataset.data_root/'001'
    # Shift annotation origin by .05 seconds; no quantization of raw expressive timing.
    path=folder/'beat_midi.txt'
    path.write_text(''.join(f'{float(line.split()[0])+.05} '+ ' '.join(line.split()[1:])+'\n'
                            for line in path.read_text().splitlines()))
    song=load_song(folder)
    melody=next(n for n in song.document.notes if n.track==1)
    assert melody.start==pytest.approx(.15)
    assert song.document.bar_edges[:3]==(0,4,8)
    assert song.document.source_data is None  # score coordinates must not masquerade as raw tick coordinates


def test_explicit_fifo_policy_preserves_overlap_and_diagnostics(tmp_path):
    mid=mido.MidiFile();tr=mido.MidiTrack();mid.tracks.append(tr)
    tr.extend([mido.Message('note_on',note=60,velocity=80),
               mido.Message('note_on',note=60,velocity=90,time=120),
               mido.Message('note_off',note=60,time=120),
               mido.Message('note_off',note=60,time=240)])
    path=tmp_path/'overlap.mid';mid.save(path)
    with pytest.raises(PipelineError,match='overlap'):
        MidoMidiIO().read(path)
    io=MidoMidiIO(note_overlap='fifo');doc=io.read(path)
    assert [(n.start,n.duration) for n in doc.notes]==[(0,.5),(.25,.75)]
    assert doc.source_data.diagnostics
    out=tmp_path/'out.mid';io.write(doc,out)
    assert io.read(out).notes==doc.notes


def test_explicit_metadata_conflict_policy_is_traceable(tmp_path):
    mid=mido.MidiFile();tr=mido.MidiTrack();mid.tracks.append(tr)
    tr.extend([mido.MetaMessage('time_signature',numerator=2,denominator=4),
               mido.MetaMessage('time_signature',numerator=4,denominator=4)])
    path=tmp_path/'conflict.mid';mid.save(path)
    io=MidoMidiIO(global_conflicts='last');doc=io.read(path)
    assert doc.bar_edges==(0,4) and doc.source_data.diagnostics
    out=tmp_path/'out.mid';io.write(doc,out)
    assert io.read(out).source_data.tracks==doc.source_data.tracks


def test_fixed_split_ledger_checked_against_sources_and_assignments(dataset,tmp_path):
    data=Pop909DataModule();data.prepare(dataset)
    ledger={k:data.manifest[k] for k in ('version','fingerprint','split_seed')}
    ledger['assignments']={r['group_id']:r['split'] for r in data.manifest['records'] if r['status']=='included'}
    path=tmp_path/'splits.json';path.write_text(json.dumps(ledger))
    config=replace(dataset,adapter_options={'split_manifest':path})
    assert Pop909DataModule().prepare(config)==data.prepare(dataset)
    ledger['fingerprint']='wrong';path.write_text(json.dumps(ledger))
    with pytest.raises(PipelineError,match='ledger'):
        Pop909DataModule().prepare(config)


def test_fifo_writer_rejects_note_intervals_it_would_silently_repair(tmp_path):
    # Nested intervals cannot be recovered by FIFO: the first release would close
    # the earlier onset. Reject instead of swapping the requested durations.
    doc=MidiDocument((Note(60,0,3,80),Note(60,1,1,90)),(0,4))
    with pytest.raises(PipelineError,match='cannot reproduce'):
        MidoMidiIO(note_overlap='fifo').write(doc,tmp_path/'nested.mid')
