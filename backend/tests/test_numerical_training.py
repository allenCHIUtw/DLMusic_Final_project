"""Numerical invariants spanning codec, network, teacher forcing, rollout, and resume."""
from dataclasses import replace
import random

import numpy as np
import pytest

torch = pytest.importorskip('torch')
torch.set_num_threads(1)

from hum2edit.adapters.checkpoints import TorchCheckpoints, read_checkpoint
from hum2edit.adapters.context import BeatContextBuilder, TrackMelodyExtractor
from hum2edit.adapters.engine import TorchTrainingEngine
from hum2edit.adapters.losses import Pop909Loss
from hum2edit.adapters.model import TorchInfillingModel
from hum2edit.adapters.tensors import tensorize, teacher_prefix
from hum2edit.adapters.tokenizer import GridTokenizer, PR_SPEC, ROLL_SPEC, PR_MASK, ROLL_MASK
from hum2edit.domain import (BarRange, Batch, Encoded, MidiDocument, Note, PipelineError,
                             TrackRole, TrainingConfig, TrainingExample, TrainingState)
from hum2edit.models.rollout import GenerationConfig, rollout


def tokens(spec=PR_SPEC, *, pad_to=None, tie=False):
    roles = tuple(TrackRole(i, r) for i, r in enumerate(('MELODY', 'BRIDGE', 'PIANO')))
    notes = (Note(60, 0, 6 if tie else 1, 80, 0, 0), Note(62, 6, 1, 90, 0, 0),
             Note(36, 4, 3, 70, 1, 1), Note(64, 4, 2, 80, 2, 2), Note(67, 8, 1, 85, 0, 0))
    doc = MidiDocument(notes, (0, 4, 8, 12), track_roles=roles)
    context = BeatContextBuilder()
    example = TrainingExample(context.build(doc, BarRange(1, 2)), context.target(doc, BarRange(1, 2)), sample_id='real-contract')
    return GridTokenizer(pad_to=pad_to).encode_training(example, TrackMelodyExtractor().extract(example.target), spec)


def engine(tmp_path, spec=PR_SPEC, dropout=0.0):
    config = TrainingConfig(tmp_path, tmp_path/'run', spec=spec, epochs=4, seed=17,
                            adapter_options={'network': {'dim': 32, 'layers': 2, 'heads': 4, 'dropout': dropout},
                                             'optimization': {'total_steps': 500, 'warmup_steps': 0, 'lr': .003,
                                                              'device': 'cpu'}})
    trainer = TorchTrainingEngine()
    trainer.initialize(config, TorchInfillingModel(), Pop909Loss())
    return trainer, config


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_prefix_reveals_only_past_and_preserves_full_humming(spec):
    original = tensorize(Batch((tokens(spec), tokens(spec)), 2))
    before = original.condition.music.clone()
    prepared = teacher_prefix(original, [0, 15])
    assert prepared.select.sum(1).tolist() == [1, 1]
    assert prepared.prefix_mask.sum(1).tolist() == [0, 15]
    assert torch.equal(original.condition.music, before)
    assert torch.equal(prepared.condition.target_mask, original.condition.target_mask)
    assert torch.equal(prepared.condition.humming, original.condition.humming)
    assert torch.equal(prepared.condition.music[prepared.prefix_mask], original.labels[prepared.prefix_mask])
    suffix = original.condition.target_mask & ~prepared.prefix_mask
    assert torch.equal(prepared.condition.music[suffix], before[suffix])
    assert torch.equal(prepared.condition.music[~original.condition.target_mask], before[~original.condition.target_mask])
    labels = original.labels.clone()
    labels[suffix] = 0
    changed = teacher_prefix(replace(original, labels=labels), [0, 15])
    assert torch.equal(changed.condition.music, prepared.condition.music)
    with pytest.raises(PipelineError, match='Prefix k'):
        teacher_prefix(original, [0, 16])


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_padding_and_batch_members_do_not_affect_valid_logits(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    net = trainer.model.network.eval()
    with torch.no_grad():
        for block in net.blocks:
            block.alpha.fill_(.5)
        small = tensorize(Batch((tokens(spec),), 1))
        padded = tensorize(Batch((tokens(spec, pad_to=80), tokens(spec, pad_to=80)), 2))
        a = net(small.condition, small.select)
        b = net(padded.condition, padded.select)
    for key in a:
        torch.testing.assert_close(a[key], b[key][:16], atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_gate_opens_then_humming_branch_receives_gradients(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    data = teacher_prefix(tensorize(Batch((tokens(spec),), 1)), [0])
    trainer.optimizer.zero_grad()
    trainer._loss(data)['total'].backward()
    net = trainer.model.network
    assert net.blocks[0].alpha.grad.abs() > 0
    assert net.hum.pitch.weight.grad.abs().sum() == 0
    trainer.optimizer.step()
    trainer.optimizer.zero_grad()
    trainer._loss(data)['total'].backward()
    assert net.hum.pitch.weight.grad.abs().sum() > 0
    assert net.blocks[0].ca.out.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_humming_switch_and_right_context_influence(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    net = trainer.model.network.eval()
    data = teacher_prefix(tensorize(Batch((tokens(spec),), 1)), [3])
    with torch.no_grad():
        for block in net.blocks:
            block.alpha.fill_(.5)
        changed_hum = data.condition.humming.clone()
        changed_hum[..., 0] += 7
        other = replace(data.condition, humming=changed_hum)
        off = torch.zeros(1, dtype=torch.bool)
        a, b = net(data.condition, data.select), net(other, data.select)
        key = next(iter(a))
        assert not torch.allclose(a[key], b[key])
        a, b = net(data.condition, data.select, off), net(other, data.select, off)
        torch.testing.assert_close(a[key], b[key])
        changed = data.condition.music.clone()
        if spec == PR_SPEC:
            changed[:, 32:, 0] = 80
        else:
            changed[:, 32:, 0, 80, 0] = 1
        c = net(replace(data.condition, music=changed), data.select, off)
        assert not torch.allclose(a[key], c[key])


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_loss_ignores_padding_and_nonselected_labels(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    data = teacher_prefix(tensorize(Batch((tokens(spec, pad_to=64),), 1)), [2])
    loss = trainer._loss(data)['total']
    labels = data.labels.clone()
    labels[~data.select] = 99999
    other = replace(data, labels=labels)
    torch.testing.assert_close(loss, trainer._loss(other)['total'])
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.model.network.parameters())
    # A batch with no optimizer supervision is never accepted as training data.
    with pytest.raises(PipelineError, match='HumTrans'):
        trainer._loss(replace(data, supervision_mask=torch.zeros_like(data.supervision_mask)))


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
@pytest.mark.parametrize('tie', [False, True])
def test_rollout_is_playable_preserves_context_and_sampling_seed(tmp_path, spec, tie):
    trainer, _ = engine(tmp_path, spec)
    sample = tokens(spec, tie=tie)
    data = tensorize(Batch((sample,), 1))
    trainer.model.network.train()
    first = rollout(trainer.model.network, data.condition, seed=9, options=GenerationConfig('sampling'))
    second = rollout(trainer.model.network, data.condition, seed=9, options=GenerationConfig('sampling'))
    assert trainer.model.network.training
    assert torch.equal(first.music, second.music)
    target = data.condition.target_mask
    assert torch.equal(first.music[~target], data.condition.music[~target])
    assert torch.equal(data.condition.music[target], torch.as_tensor(PR_MASK if spec == PR_SPEC else ROLL_MASK).expand_as(data.condition.music[target]))
    values = sample.condition.values
    generated = Encoded(replace(values, music=first.music[0].numpy()), values.valid_mask, spec)
    segment = GridTokenizer().decode(generated, 4)
    assert all(0 <= n.start < n.start+n.duration <= 4 for n in segment.notes)


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_checkpoint_restores_rng_optimizer_and_exact_subsequent_steps(tmp_path, spec):
    trainer, config = engine(tmp_path, spec, dropout=.1)
    batch = Batch((tokens(spec),), 1)
    trainer.train_step(batch)
    path = tmp_path/'checkpoint.pt'
    checkpoints = TorchCheckpoints()
    checkpoints.save(path, trainer, config, TrainingState(epoch=1))
    identities = [id(p) for p in trainer.model.network.parameters()]
    trainer.model.load(path, spec)
    assert identities == [id(p) for p in trainer.model.network.parameters()]
    expected_random = (random.random(), np.random.random(), torch.rand(1))
    expected = [trainer.train_step(batch) for _ in range(3)]
    weights = {k: v.clone() for k, v in trainer.model.network.state_dict().items()}
    _, same = engine(tmp_path, spec, dropout=.1)
    # Operational cache/evaluation settings can be changed on an old checkpoint
    # without changing subsequent optimizer updates or RNG restoration.
    same = replace(same, adapter_options={**same.adapter_options, 'song_cache_size':1024,
                   'validation':{'generation_samples':1,'full_generation_every':5}})
    resumed = TorchTrainingEngine()
    resumed.initialize(same, TorchInfillingModel(), Pop909Loss())
    state = checkpoints.restore(path, resumed, same)
    assert state.epoch == 1 and resumed.step == 1
    assert expected_random[0] == random.random() and expected_random[1] == np.random.random()
    torch.testing.assert_close(expected_random[2], torch.rand(1), atol=0, rtol=0)
    assert expected == [resumed.train_step(batch) for _ in range(3)]
    for key, value in weights.items():
        torch.testing.assert_close(value, resumed.model.network.state_dict()[key], atol=0, rtol=0)
    assert resumed.scheduler.state_dict() == trainer.scheduler.state_dict()
    changed = replace(same, seed=19)
    incompatible = TorchTrainingEngine()
    incompatible.initialize(changed, TorchInfillingModel(), Pop909Loss())
    with pytest.raises(PipelineError, match='metadata mismatch'):
        checkpoints.restore(path, incompatible, changed)
    loaded = TorchInfillingModel()
    output = loaded.generate(tokens(spec).condition, path, 0)
    assert GridTokenizer().decode(output, 4).duration == 4
    with pytest.raises(PipelineError, match='ModelSpec'):
        loaded.load(path, ROLL_SPEC if spec == PR_SPEC else PR_SPEC)


def test_rejects_legacy_checkpoint_and_invalid_style(tmp_path):
    path = tmp_path/'legacy.pt'
    torch.save({'model': {}, 'model_args': {}}, path)
    with pytest.raises(PipelineError, match='legacy'):
        read_checkpoint(path)
    trainer, config = engine(tmp_path)
    config = replace(config, adapter_options={**config.adapter_options, 'optimization': {'style_weight': -0.5}})
    with pytest.raises(PipelineError, match='style_weight'):
        trainer.initialize(config, TorchInfillingModel(), Pop909Loss())


def test_real_data_pipeline_epoch_resume_matches_uninterrupted_training(tmp_path):
    from test_pop909_data import make_song
    from hum2edit.adapters.factory import build_runtime
    from hum2edit.workflows import TrainingPipeline, evaluate
    root = tmp_path/'POP909'
    for sid in range(1, 5):
        make_song(root, sid, bars=8)
    config = TrainingConfig(root, tmp_path/'uninterrupted', epochs=2, seed=3,
                            adapter_options={'batch_size': 1, 'window_bars': 4, 'mask_bars': [1],
                                             'max_windows_per_split': {'train': 2, 'validation': 1},
                                             'network': {'dim': 16, 'heads': 2, 'layers': 1, 'dropout': .1},
                                             'optimization': {'total_steps': 4, 'warmup_steps': 0},
                                             'validation': {'generation_samples': 1, 'full_generation_every': 2},
                                             'augmentation': {'enabled': False}, 'humming': {'enabled': False}})
    full_runtime = build_runtime()
    full_state = TrainingPipeline(full_runtime).run(config)
    interrupted = replace(config, output_dir=tmp_path/'interrupted', epochs=1)
    TrainingPipeline(build_runtime()).run(interrupted)
    resumed_config = replace(interrupted, epochs=2, resume=interrupted.output_dir/'last.pt')
    resumed_runtime = build_runtime()
    resumed_state = TrainingPipeline(resumed_runtime).run(resumed_config)
    assert full_state == resumed_state
    for key, expected in full_runtime.model.network.state_dict().items():
        torch.testing.assert_close(expected, resumed_runtime.model.network.state_dict()[key], atol=0, rtol=0)
    # Independent evaluator reads the saved network; no answer prefixes enter rollout.
    values = evaluate(build_runtime(), config, config.output_dir/'last.pt', 'validation')
    assert values == full_state.history[-1]['validation']
    baseline_config = replace(config, output_dir=tmp_path/'always_full', adapter_options={
        key:value for key,value in config.adapter_options.items() if key != 'validation'})
    baseline_runtime = build_runtime()
    baseline_state = TrainingPipeline(baseline_runtime).run(baseline_config)
    assert baseline_state.best == full_state.best
    assert [row['validation']['loss'] for row in baseline_state.history] == [
        row['validation']['loss'] for row in full_state.history]
    for key, expected in baseline_runtime.model.network.state_dict().items():
        torch.testing.assert_close(expected, full_runtime.model.network.state_dict()[key], atol=0, rtol=0)


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_rollout_rejects_clean_target_tokens(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    data = tensorize(Batch((tokens(spec),), 1))
    revealed = teacher_prefix(data, [1])
    with pytest.raises(PipelineError, match='all-MASK'):
        rollout(trainer.model.network, revealed.condition)


def test_state_balance_uses_only_train_labels_and_records_effective_weights(tmp_path):
    from types import SimpleNamespace
    trainer, config = engine(tmp_path, ROLL_SPEC)
    sample = tokens(ROLL_SPEC)
    calls = []
    class Data:
        limits = {'train': 1}
        manifest = None
        def examples(self, split, epoch, seed):
            calls.append((split, epoch, seed))
            assert split == 'train'
            yield SimpleNamespace(sample_id='TRAIN-only-calibration')
    builder = SimpleNamespace(build=lambda *args, **kwargs: Batch((sample,), 1))
    config = replace(config, adapter_options={**config.adapter_options,
                     'optimization': {'total_steps': 500, 'state_class_weights': 'train-balanced'}})
    balanced = TorchTrainingEngine(Data(), builder)
    balanced.initialize(config, TorchInfillingModel(), Pop909Loss())
    states = sample.labels[..., 0][sample.supervision_mask[..., 0]]
    counts = np.bincount(states, minlength=3)
    assert balanced.balance['counts'] == counts.tolist()
    assert balanced.balance['sample_ids'] == ['TRAIN-only-calibration']
    np.testing.assert_allclose(balanced.losses.state_class_weights, counts.max()/counts.clip(min=1))
    assert calls == [('train', 1, config.seed)]
    assert balanced.metadata['state_balance'] == balanced.balance
