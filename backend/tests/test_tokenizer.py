from dataclasses import replace
import numpy as np
import pytest

from hum2edit.adapters.context import BeatContextBuilder, TrackMelodyExtractor
from hum2edit.adapters.tokenizer import (GridTokenizer, PR_SPEC, ROLL_SPEC, PR_MASK, PR_PAD,
    ROLL_MASK, ROLL_PAD, HOLD, SUSTAIN, ONSET, NO_VEL, _encode_pr, _encode_roll)
from hum2edit.domain import (BarRange, ChordCondition, ChordSpan, Encoded, Melody, MidiDocument,
    ModelSpec, Note, NoteTie, PipelineError, Segment, TrackRole, TrainingExample)

ROLES=(TrackRole(1,'MELODY'),TrackRole(2,'BRIDGE'),TrackRole(3,'PIANO'))


def example(notes=None):
    if notes is None:
        notes=(Note(72,0,1,80,1,0),Note(74,4,1,96,1,0),Note(76,5,2,64,1,0),
               Note(36,4,3,48,2,1),Note(60,4,2,80,3,2),Note(64,4,1,112,3,2),
               Note(67,4,3,64,3,2),Note(72,8,1,90,1,0))
    doc=MidiDocument(notes,(0,4,8,12),track_roles=ROLES)
    builder=BeatContextBuilder();gap=BarRange(1,2)
    return TrainingExample(builder.build(doc,gap),builder.target(doc,gap),sample_id='fixture')


def humming(sample):
    return TrackMelodyExtractor().extract(sample.target)


def reconstructed(tokens, tokenizer):
    values=tokens.condition.values
    music=values.music.copy();music[values.target_mask]=tokens.labels[values.target_mask]
    return tokenizer.decode(Encoded(replace(values,music=music),values.valid_mask,tokens.condition.spec),
                            (values.layout.gap_end-values.layout.gap_start)/4)


@pytest.mark.parametrize('spec,mask,pad',[(PR_SPEC,PR_MASK,PR_PAD),(ROLL_SPEC,ROLL_MASK,ROLL_PAD)])
def test_inputs_labels_padding_and_loss_masks_are_distinct(spec,mask,pad):
    sample=example();tokenizer=GridTokenizer(pad_to=64)
    batch=tokenizer.encode_training(sample,humming(sample),spec);inputs=batch.condition.values
    assert inputs.valid_mask.shape==(64,) and inputs.valid_mask.sum()==48
    assert inputs.target_mask.sum()==16
    assert np.all(inputs.music[16:32]==mask)
    assert np.all(inputs.music[48:]==pad)
    assert np.all(batch.labels[:16]==pad) and np.all(batch.labels[32:]==pad)
    assert not batch.supervision_mask[:16].any() and not batch.supervision_mask[32:].any()
    assert not inputs.humming[:16].any() and not inputs.humming[32:].any()
    assert not hasattr(inputs,'labels')
    if spec==ROLL_SPEC:
        assert np.array_equal(batch.supervision_mask[16:32,...,1],batch.labels[16:32,...,0]==ONSET)


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_changing_clean_target_never_changes_condition(spec):
    sample=example();tokenizer=GridTokenizer();hum=humming(sample)
    first=tokenizer.encode_training(sample,hum,spec)
    changed=replace(sample,target=replace(sample.target,notes=tuple(replace(n,pitch=n.pitch+1) for n in sample.target.notes)))
    other=tokenizer.encode_training(changed,hum,spec)
    assert np.array_equal(first.condition.values.music,other.condition.values.music)
    assert np.array_equal(first.condition.values.humming,other.condition.values.humming)
    assert first.condition.values.layout==other.condition.values.layout
    assert first.condition.values.diagnostics==other.condition.values.diagnostics
    assert not np.array_equal(first.labels,other.labels)
    # Mutating labels also cannot mutate music through an alias.
    original=first.condition.values.music.copy();first.labels[:]=0
    assert np.array_equal(first.condition.values.music,original)


def test_piano_roll_roundtrip_preserves_polyphony_role_timing_and_reattack():
    sample=example();tokenizer=GridTokenizer()
    result=reconstructed(tokenizer.encode_training(sample,humming(sample),ROLL_SPEC),tokenizer)
    key=lambda n:(n.track,n.channel,n.pitch,n.start,n.duration)
    assert sorted(map(key,result.notes))==sorted(map(key,sample.target.notes))
    a=Segment((Note(60,0,1,80,3,2),Note(60,1,1,90,3,2)),2,track_roles=ROLES)
    tokens,_=_encode_roll(a)
    assert tokens[0,2,60,0]==ONSET and tokens[4,2,60,0]==ONSET


def test_overlap_truncation_and_same_cell_policy_is_explicit():
    seg=Segment((Note(60,0,3,80,3,2),Note(60,1,1,90,3,2)),4,track_roles=ROLES)
    grid,stats=_encode_roll(seg)
    assert stats['same_pitch_truncations']==1
    assert grid[4,2,60,0]==ONSET and grid[8,2,60,0]==0  # never resume old note
    seg=replace(seg,notes=(Note(60,.01,.5,100,3,2),Note(60,.10,1,40,3,2)))
    grid,stats=_encode_roll(seg)
    assert stats['same_cell_onset_collisions']==1
    assert grid[0,2,60,1]==2  # latest actual onset wins, even with lower velocity


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_leading_hold_uses_only_visible_boundary_and_reports_ties(spec):
    sample=example((Note(60,2,8,88,1,0),))
    tokenizer=GridTokenizer();batch=tokenizer.encode_training(sample,humming(sample),spec)
    if spec==PR_SPEC:
        assert batch.labels[16,0]==HOLD
    else:
        assert batch.labels[16,0,60,0]==SUSTAIN
        assert batch.labels[16,0,60,1]==NO_VEL
    result=reconstructed(batch,tokenizer)
    assert [(n.pitch,n.start,n.duration) for n in result.notes]==[(60,0,4)]
    assert result.ties_in and result.ties_out


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_decoder_rejects_mask_and_invalid_velocity_states(spec):
    tokenizer=GridTokenizer();sample=example()
    batch=tokenizer.encode_training(sample,humming(sample),spec)
    with pytest.raises(PipelineError,match='MASK/PAD'):
        tokenizer.decode(batch.condition,4)
    music=batch.condition.values.music.copy();music[16:32]=batch.labels[16:32]
    if spec==PR_SPEC:
        music[16,3]=NO_VEL
    else:
        music[16,0,74,1]=NO_VEL
    values=replace(batch.condition.values,music=music)
    with pytest.raises(PipelineError,match='[Vv]elocity'):
        tokenizer.decode(Encoded(values,values.valid_mask,spec),4)


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_orphan_hold_rejected(spec):
    sample=example();tokenizer=GridTokenizer()
    batch=tokenizer.encode_training(sample,humming(sample),spec)
    music=batch.labels.copy()
    if spec==PR_SPEC:
        music[16,0]=HOLD
    else:
        music[16,0,74,0]=SUSTAIN;music[16,0,74,1]=NO_VEL
    values=replace(batch.condition.values,music=music)
    with pytest.raises(PipelineError,match='Orphan'):
        tokenizer.decode(Encoded(values,values.valid_mask,spec),4)


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_humtrans_is_metric_only_without_fake_accompaniment(spec):
    sample=example((Note(60,0,1,80,1,0),Note(64,4,1,80,1,0)))
    roles=(ROLES[0],)
    sample=replace(sample,source='humtrans',context=replace(sample.context,track_roles=roles),
                   target=replace(sample.target,track_roles=roles),real_humming=humming(sample))
    batch=GridTokenizer().encode_training(sample,sample.real_humming,spec)
    assert not batch.supervision_mask.any() and batch.metric_mask.any()
    if spec==PR_SPEC:
        assert not batch.metric_mask[:,1:].any()
    else:
        assert not batch.metric_mask[:,1:].any() and not batch.metric_mask[...,1].any()


def test_version_chord_role_and_window_validation():
    sample=example();tokenizer=GridTokenizer();hum=humming(sample)
    with pytest.raises(PipelineError,match='ModelSpec'):
        tokenizer.encode(sample.context,hum,ModelSpec('grid16-four-stream-v1'))
    with pytest.raises(PipelineError,match='bounds'):
        tokenizer.encode(replace(sample.context,window_start=None,window_end=None),hum,PR_SPEC)
    chord=ChordCondition((ChordSpan(4,8,0,'maj'),),'abs','user')
    with pytest.raises(PipelineError,match='Chord'):
        tokenizer.encode(replace(sample.context,chord_condition=chord),hum,PR_SPEC)
    with pytest.raises(PipelineError,match='pad_to'):
        GridTokenizer(pad_to=4).encode(sample.context,hum,PR_SPEC)
    with pytest.raises(PipelineError,match='metadata'):
        tokenizer.encode_training(replace(sample,target=replace(sample.target,track_roles=())),hum,PR_SPEC)


def test_humming_is_relative_and_stays_in_B():
    sample=example();tokenizer=GridTokenizer();hum=humming(sample)
    x=tokenizer.encode(sample.context,hum,PR_SPEC).values.humming
    shifted=replace(hum,notes=tuple(replace(n,pitch=n.pitch+3) for n in hum.notes))
    y=tokenizer.encode(sample.context,shifted,PR_SPEC).values.humming
    assert np.array_equal(x,y)
    assert set(x[:,1]).issubset({0,1})


def test_pr_information_loss_and_unchanged_output_classes():
    a=Segment((Note(60,0,1,80,3,2),),4,track_roles=ROLES)
    b=replace(a,notes=(Note(72,0,3,80,3,2),))
    assert np.array_equal(_encode_pr(a)[0],_encode_pr(b)[0])
    x=_encode_pr(Segment((Note(60,0,1,80,1,0),),4,track_roles=ROLES))[0]
    assert list(x[:5,0])==[60,HOLD,HOLD,HOLD,129]


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_variable_length_collation_pads_without_labels_in_inputs(spec):
    from hum2edit.adapters.tokenizer import collate_training
    tokenizer=GridTokenizer();sample=example();hum=humming(sample)
    first=tokenizer.encode_training(sample,hum,spec)
    shorter=replace(sample,context=replace(sample.context,after=(),window_end=8))
    second=tokenizer.encode_training(shorter,hum,spec)
    batch=collate_training((first,second))
    assert batch.condition.values.music.shape[:2]==(2,48)
    assert not batch.condition.values.valid_mask[1,32:].any()
    assert not batch.supervision_mask[1,32:].any()
    assert not hasattr(batch.condition.values,'labels')
    before=batch.condition.values.music.copy();batch.labels[:]=0
    assert np.array_equal(before,batch.condition.values.music)
    with pytest.raises(PipelineError,match='empty'):
        collate_training(())


def test_unknown_channels_and_mixed_spec_batches_rejected():
    from hum2edit.adapters.tokenizer import collate_training
    sample=example();tokenizer=GridTokenizer();hum=humming(sample)
    first=tokenizer.encode_training(sample,hum,PR_SPEC)
    second=tokenizer.encode_training(sample,hum,ROLL_SPEC)
    with pytest.raises(PipelineError,match='mix'):
        collate_training((first,second))
    mixed=Segment((Note(60,0,1,80,3,0),Note(64,1,1,80,3,1)),4,track_roles=ROLES)
    with pytest.raises(PipelineError,match='channels'):
        _encode_roll(mixed)


@pytest.mark.parametrize('codec',[_encode_pr,_encode_roll])
def test_short_note_minimum_and_rounded_outside_onset_are_counted(codec):
    segment=Segment((Note(60,.12,.01,80,1,0),Note(64,3.99,.01,80,1,0)),4,track_roles=ROLES)
    grid,stats=codec(segment)
    assert stats['onsets_rounded_outside']==1
    if codec==_encode_pr:
        assert grid[0,0]==60 and grid[1,0]==129
    else:
        assert grid[0,0,60,0]==ONSET and grid[1,0,60,0]==0


def test_data_factory_provides_real_preprocessing_and_optional_training():
    from hum2edit.adapters.factory import build_runtime
    runtime=build_runtime()
    assert isinstance(runtime.tokenizer,GridTokenizer)
    assert runtime.batch_builder is not None
    try:
        import torch
    except ImportError:
        assert runtime.model is None
        assert 'model' in runtime.missing('train')
    else:
        assert runtime.model is not None and runtime.missing('train') == []
        assert runtime.model.network is None  # no random network/checkpoint fabricated by the factory
    assert runtime.midi_merger is not None
    if runtime.model is not None:
        assert runtime.missing('infer') == []
    assert 'humming_transcriber' in runtime.missing('infer', audio=True)
