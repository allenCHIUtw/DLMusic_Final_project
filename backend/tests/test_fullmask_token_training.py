"""Regression coverage for the selected full-mask / role-preserving policy."""
from dataclasses import replace

import numpy as np
import pytest

from hum2edit.adapters.context import BeatContextBuilder
from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.humming import JointMidiAugmenter
from hum2edit.adapters.tokenizer import (PR_SPEC, ROLL_SPEC, PR_MASK, PR_PAD, HOLD, REST,
                                         GridTokenizer, transpose_pr_tokens, _left_for)
from hum2edit.domain import (BarRange, Batch, Encoded, MidiDocument, Note, PipelineError,
                             TrackRole, TrainingConfig, TrainingExample, TrainingState)


def threshold_example():
    roles=tuple(TrackRole(i,r) for i,r in enumerate(('MELODY','BRIDGE','PIANO')))
    source=MidiDocument((Note(72,0,12,80,0,0), Note(54,0,12,70,2,2),
                         Note(54,6,1,70,2,2), Note(64,4,1,90,1,1)),
                        (0,4,8,12),track_roles=roles)
    context=BeatContextBuilder()
    return TrainingExample(context.build(source,BarRange(1,2)),
                           context.target(source,BarRange(1,2)),sample_id='threshold-crossing')


def build(tmp_path,spec,mode='token',shift=6,split='train'):
    runtime=build_runtime()
    config=TrainingConfig(tmp_path,tmp_path/'out',spec=spec,adapter_options={
        'augmentation':{'mode':mode,'transpose':[shift,shift],'velocity_scale':[1.2,1.2]},
        'humming':{'enabled':False}})
    runtime.batch_builder.configure(config)
    return runtime.batch_builder.build(Batch((threshold_example(),),1),split=split,
                                       epoch=1,seed=0,batch_index=0,spec=spec).payload[0]


def test_token_shift_keeps_bass_across_threshold_and_retains_boundary_sustain(tmp_path):
    token,retok=build(tmp_path,PR_SPEC),build(tmp_path,PR_SPEC,'retok')
    t=token.condition.values.target_mask
    # G3-adjacent bass54 becomes pitch60, but remains bass rather than harmony.
    assert token.labels[t][8,1]==60
    assert token.labels[t][8,2]==0
    assert np.all(retok.labels[t,1]==REST)
    assert retok.labels[t][8,2] == 1  # pitch60 => C pitch class
    assert token.labels[t][0,1]==HOLD
    assert _left_for(token.condition.values.layout,'BASS').pitch==60
    np.testing.assert_array_equal(token.labels[t,0],retok.labels[t,0])
    np.testing.assert_array_equal(token.labels[t,3],retok.labels[t,3])
    np.testing.assert_array_equal(token.condition.values.humming,retok.condition.values.humming)
    np.testing.assert_array_equal(token.condition.values.music[t],np.broadcast_to(PR_MASK,token.labels[t].shape))
    # Filling only for codec verification must decode an inherited bass at60.
    values=token.condition.values;music=values.music.copy();music[t]=token.labels[t]
    decoded=GridTokenizer().decode(Encoded(replace(values,music=music),values.valid_mask,PR_SPEC),4)
    assert any(n.track==1 and n.pitch==60 and n.start==0 for n in decoded.notes)
    assert any(n.track==1 and n.pitch==60 and n.start==2 for n in decoded.notes)


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_token_policy_zero_shift_and_evaluation_do_not_change_encoding(tmp_path,spec):
    a,b=build(tmp_path,spec,shift=0),build(tmp_path,spec,'retok',shift=0)
    np.testing.assert_array_equal(a.labels,b.labels)
    np.testing.assert_array_equal(a.condition.values.music,b.condition.values.music)
    a,b=build(tmp_path,spec,split='validation'),build(tmp_path,spec,'retok',split='validation')
    np.testing.assert_array_equal(a.labels,b.labels)
    np.testing.assert_array_equal(a.condition.values.music,b.condition.values.music)
    if spec==ROLL_SPEC:
        a,b=build(tmp_path,spec),build(tmp_path,spec,'retok')
        np.testing.assert_array_equal(a.labels,b.labels)


def test_token_rotation_preserves_sentinels_and_rejects_mask_padding_and_overflow():
    base=np.array([[54,48,(1<<11)|(1<<2),4],[HOLD,REST,0,8]])
    result=transpose_pr_tokens(base,2)
    np.testing.assert_array_equal(result,[[56,50,(1<<1)|(1<<4),4],[HOLD,REST,0,8]])
    np.testing.assert_array_equal(base,transpose_pr_tokens(result,-2))
    for invalid in (PR_MASK[None],PR_PAD[None]):
        with pytest.raises(PipelineError,match='MASK/PAD'):
            transpose_pr_tokens(invalid,1)
    with pytest.raises(PipelineError,match='pitch range'):
        transpose_pr_tokens(np.array([[127,48,0,4]]),1)
    with pytest.raises(PipelineError,match='augmentation.mode'):
        JointMidiAugmenter(mode='unknown')


@pytest.mark.parametrize('spec',[PR_SPEC,ROLL_SPEC])
def test_engine_supervises_every_gap_frame_without_revealing_labels(tmp_path,spec):
    torch=pytest.importorskip('torch')
    from test_numerical_training import engine,tokens
    from hum2edit.adapters.tensors import tensorize,teacher_prefix
    trainer,_=engine(tmp_path,spec)
    raw=Batch((tokens(spec,pad_to=64),),1)
    original=tensorize(raw,trainer.model.device)
    forward=trainer.model.forward;captured={}
    def observe(batch):
        captured['data']=batch.payload
        result=forward(batch)
        for value in result.values():value.retain_grad()
        captured['logits']=result
        return result
    trainer.model.forward=observe
    trainer.train_step(raw)
    data=captured['data']
    assert data.select.sum()==16 and not data.prefix_mask.any()
    assert torch.equal(data.select,original.condition.target_mask)
    assert torch.equal(data.condition.music,original.condition.music)
    logits=captured['logits']['melody' if spec==PR_SPEC else 'state']
    assert logits.shape[0]==16
    assert (logits.grad.flatten(1).abs().sum(1)>0).all()  # each frame contributes
    with pytest.raises(PipelineError,match='Full-mask'):
        trainer.train_step(Batch(teacher_prefix(original,[3]),1))


def test_validation_selects_full_mask_loss_and_legacy_weights_remain_inference_only(tmp_path):
    torch=pytest.importorskip('torch')
    from test_numerical_training import engine,tokens
    from hum2edit.adapters.tensors import tensorize
    from hum2edit.adapters.model import TorchInfillingModel
    from hum2edit.adapters.checkpoints import TorchCheckpoints,LEGACY_FORMAT,read_checkpoint
    from hum2edit.adapters.engine import LEGACY_TRAINING_POLICY
    trainer,config=engine(tmp_path)
    raw=Batch((tokens(),),1)
    trainer.model.network.eval()
    expected=float(trainer._loss(tensorize(raw,trainer.model.device))['total'].detach())
    metrics=trainer.validation_loss_step(raw)
    assert metrics['loss']==metrics['all_mask_loss']==expected
    assert 'prefix_loss' in metrics
    path=tmp_path/'new.pt';store=TorchCheckpoints();store.save(path,trainer,config,TrainingState())
    checkpoint=read_checkpoint(path)
    checkpoint['format']=LEGACY_FORMAT
    checkpoint['training_policy']=LEGACY_TRAINING_POLICY
    checkpoint['metadata']['training_policy']=LEGACY_TRAINING_POLICY
    checkpoint['metadata'].pop('effective_augmentation')
    legacy=tmp_path/'old.pt';torch.save(checkpoint,legacy)
    loaded=TorchInfillingModel();loaded.load(legacy,PR_SPEC)
    with pytest.raises(PipelineError,match='old prefix checkpoints'):
        store.restore(legacy,trainer,config)
