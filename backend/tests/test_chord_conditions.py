"""Chord timing, augmentation, condition isolation, paired F1 and resume."""
from dataclasses import replace

import numpy as np
import pytest

from hum2edit.domain import (BarRange, Batch, ChordCondition, Note, PitchClassChordSpan,
                             PipelineError, TrainingConfig, TrainingState)
from hum2edit.adapters.chords import ChordConfig, pitch_class_spans
from hum2edit.adapters.context import BeatContextBuilder, TrackMelodyExtractor
from hum2edit.adapters.factory import build_runtime, build_cl_runtime
from hum2edit.adapters.tokenizer import GridTokenizer, PR_SPEC, ROLL_SPEC, PR_MASK
from test_fullmask_token_training import threshold_example


def chord_example():
    example = threshold_example()
    chords = ChordCondition(encoding='pcset', source='dataset_annotation', pitch_class_spans=(
        PitchClassChordSpan(4, 6, (0, 4, 7)),
        PitchClassChordSpan(6, 7, (2, 7, 11)),
        # 7--7.5 is unknown; 7.5--8 explicitly means known no-chord.
        PitchClassChordSpan(7.5, 8, ()),
    ))
    return replace(example, context=replace(example.context, chord_condition=chords))


def encode(spec=PR_SPEC, pad_to=64):
    example = chord_example()
    return GridTokenizer(pad_to=pad_to).encode_training(
        example, TrackMelodyExtractor().extract(example.target), spec)


def trainer_config(tmp_path, *, dropout=.15, spec=PR_SPEC):
    return TrainingConfig(tmp_path, tmp_path/'run', seed=7, spec=spec, adapter_options={
        'chords': {'enabled': True, 'dropout': dropout},
        'network': {'dim': 16, 'layers': 1, 'heads': 2, 'dropout': .1},
        'optimization': {'total_steps': 8, 'warmup_steps': 0, 'device': 'cpu'},
    })


def trainer(config):
    from hum2edit.adapters.engine import TorchTrainingEngine
    from hum2edit.adapters.losses import Pop909Loss
    from hum2edit.adapters.model import TorchInfillingModel
    engine = TorchTrainingEngine()
    engine.initialize(config, TorchInfillingModel(), Pop909Loss())
    return engine


def test_sweep_keeps_overlapping_octaves_and_omits_unknown_gaps():
    spans = pitch_class_spans((Note(60, 0, 1, 80), Note(72, .5, 1, 80),
                              Note(64, 0, 1, 80), Note(67, 2, 1, 80)))
    assert spans == (PitchClassChordSpan(0, 1, (0, 4)),
                     PitchClassChordSpan(1, 1.5, (0,)), PitchClassChordSpan(2, 3, (7,)))


def test_grid_samples_changes_and_distinguishes_unknown_no_chord_and_padding():
    values = encode().condition.values
    assert np.all(values.music[values.target_mask] == PR_MASK)
    np.testing.assert_array_equal(values.chords[16:24].sum(0), [8,0,0,0,8,0,0,8,0,0,0,0])
    assert set(np.flatnonzero(values.chords[24])) == {2, 7, 11}
    assert values.chord_available[24:28].all()
    assert not values.chord_available[28:30].any()
    assert values.chord_available[30:32].all()  # known no-chord, zero vector
    assert not values.chords[30:32].any()
    assert not values.chord_available[~values.target_mask].any()
    assert not values.chords[~values.target_mask].any()


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
@pytest.mark.parametrize('mode', ['token', 'retok'])
def test_augmentation_shifts_chords_exactly_once_with_music(tmp_path, spec, mode):
    runtime = build_runtime()
    config = TrainingConfig(tmp_path, tmp_path/'out', spec=spec, adapter_options={
        'chords': {'enabled': True},
        'augmentation': {'mode': mode, 'transpose': [2,2], 'velocity_scale': [1,1]},
        'humming': {'enabled': False}})
    runtime.batch_builder.configure(config)
    def build(split):
        return runtime.batch_builder.build(Batch((chord_example(),), 1), split=split,
            epoch=1, seed=0, batch_index=0, spec=spec).payload[0]
    shifted, original = build('train'), build('validation')
    np.testing.assert_array_equal(shifted.condition.values.chords,
                                 np.roll(original.condition.values.chords, 2, axis=-1))
    np.testing.assert_array_equal(shifted.condition.values.chord_available,
                                 original.condition.values.chord_available)
    assert set(np.flatnonzero(shifted.condition.values.chords[16])) == {2, 6, 9}
    if spec == PR_SPEC and mode == 'token':
        assert shifted.labels[24, 1] == original.labels[24, 1] + 2
    elif spec == PR_SPEC:
        # retok deliberately reassigns bass54 -> harmony56 across the G3 boundary.
        assert shifted.labels[24, 1] == 129
        assert shifted.labels[24, 2] & (1 << 8)
    else:
        # threshold example has an onset at beat6, originally MIDI54.
        assert shifted.labels[24, 2, 56, 0] == 1


def test_cl_opt_in_keeps_score_splits_and_targets_identical(tmp_path):
    from test_pop909_cl_data import cl_release
    from hum2edit.adapters.datasets_cl import Pop909CLDataModule, load_cl_song
    root = tmp_path/'processed'
    cl_release(root, count=4)
    config = TrainingConfig(root, tmp_path/'out')
    baseline = Pop909CLDataModule()
    splits = baseline.prepare(config)
    enabled = Pop909CLDataModule()
    assert enabled.prepare(replace(config, adapter_options={'chords': {'enabled': True}})) == splits
    a, b = next(baseline.examples('validation')), next(enabled.examples('validation'))
    assert a.target == b.target and a.sample_id == b.sample_id
    assert a.context.chord_condition.encoding == 'none'
    assert b.context.chord_condition.source == 'dataset_annotation'
    assert all(s.start >= b.context.start and s.end <= b.context.end
               for s in b.context.chord_condition.pitch_class_spans)
    doc = load_cl_song(root/'001.mid', include_chords=True).document
    assert doc.pitch_class_chord_annotations
    assert all(n.pitch != 20 for n in doc.notes)
    assert doc.bar_edges[-1] < 120
    assert doc.source_data is None
    # Generic context building (including default inference) never promotes labels.
    assert BeatContextBuilder().build(doc, BarRange(1,2)).chord_condition.encoding == 'none'


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_network_switch_unknown_padding_and_chord_gradients(tmp_path, spec):
    torch = pytest.importorskip('torch')
    from hum2edit.adapters.tensors import tensorize
    engine = trainer(trainer_config(tmp_path, spec=spec))
    net = engine.model.network.eval()
    data = tensorize(Batch((encode(spec),), 1))
    other = replace(data.condition, chords=torch.roll(data.condition.chords, 1, -1))
    off = torch.zeros(1, dtype=torch.bool)
    with torch.no_grad():
        a = net(data.condition, data.select, chord_on=off)
        b = net(other, data.select, chord_on=off)
        missing = net(replace(data.condition, chords=None, chord_available=None), data.select)
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            torch.testing.assert_close(a[key], missing[key], atol=0, rtol=0)
        on = net(data.condition, data.select)
        assert any(not torch.allclose(on[k], a[k]) for k in a)
        changed = data.condition.chords.clone()
        ignored = ~data.condition.target_mask | ~data.condition.chord_available
        changed[ignored] = 1 - changed[ignored]
        ignored_output = net(replace(data.condition, chords=changed), data.select)
        for key in on:
            torch.testing.assert_close(on[key], ignored_output[key], atol=0, rtol=0)
    engine._loss(data)['total'].backward()
    assert net.chord_encoder[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('probability, expected', [(0., True), (1., False)])
def test_dropout_is_per_sample_and_keeps_labels(tmp_path, probability, expected):
    torch = pytest.importorskip('torch')
    engine = trainer(trainer_config(tmp_path, dropout=probability))
    raw = Batch((encode(), encode()), 2)
    original = engine.model.forward
    captured = []
    def observe(batch):
        captured.append(batch.payload)
        return original(batch)
    engine.model.forward = observe
    engine.train_step(raw)
    assert captured[0].chord_on.tolist() == [expected, expected]
    np.testing.assert_array_equal(captured[0].labels[0].numpy(), raw.payload[0].labels)
    assert torch.all(captured[0].condition.music[captured[0].select] == torch.tensor(PR_MASK))


def test_validation_uses_same_samples_seed_and_labels_for_both_f1_modes(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    import hum2edit.adapters.engine as module
    engine = trainer(trainer_config(tmp_path))
    original = module.rollout
    calls = []
    def observe(network, condition, **kwargs):
        calls.append((condition, kwargs))
        return original(network, condition, **kwargs)
    monkeypatch.setattr(module, 'rollout', observe)
    metrics = engine.validation_step(Batch((encode(),), 1))
    assert calls[0][0] is calls[1][0]
    assert calls[0][1]['seed'] == calls[1][1]['seed']
    assert calls[1][1]['chord_on'].tolist() == [False]
    for mode in ('on','off'):
        for kind in ('', 'melody_', 'accompaniment_'):
            assert 0 <= metrics[f'chord_{mode}_generated_{kind}note_f1'] <= 1
    assert metrics['loss'] == (metrics['chord_on_loss'] + metrics['chord_off_loss']) / 2
    assert metrics['chord_coverage'] == .875


def test_chord_checkpoint_resume_and_frontend_style_no_chord_generation(tmp_path):
    torch = pytest.importorskip('torch')
    from hum2edit.adapters.checkpoints import TorchCheckpoints
    from hum2edit.adapters.model import TorchInfillingModel
    from test_numerical_training import tokens
    config = trainer_config(tmp_path)
    engine = trainer(config)
    raw = Batch((encode(),), 1)
    engine.train_step(raw)
    path = tmp_path/'checkpoint.pt'
    store = TorchCheckpoints()
    store.save(path, engine, config, TrainingState(epoch=1))
    expected = engine.train_step(raw)
    resumed = trainer(config)
    store.restore(path, resumed, config)
    assert expected == resumed.train_step(raw)
    for key, value in engine.model.network.state_dict().items():
        torch.testing.assert_close(value, resumed.model.network.state_dict()[key], atol=0, rtol=0)
    # Frontend/inference context has no chord condition, even with a chord-trained checkpoint.
    plain = tokens().condition
    assert not plain.values.chord_available.any()
    generated = TorchInfillingModel().generate(plain, path, 0)
    assert GridTokenizer().decode(generated, 4).duration == 4


def test_cl_pipeline_reports_paired_f1_for_subset_full_valid_and_test(tmp_path):
    pytest.importorskip('torch')
    from test_pop909_cl_data import cl_release
    from hum2edit.workflows import TrainingPipeline, evaluate
    root = tmp_path/'processed'
    cl_release(root, count=4)
    config = replace(trainer_config(tmp_path), data_root=root, epochs=2,
        adapter_options={**trainer_config(tmp_path).adapter_options,
            'batch_size': 1, 'window_bars': 4, 'mask_bars': [1],
            'max_windows_per_split': {'train': 1, 'validation': 2, 'test': 1},
            'augmentation': {'enabled': False}, 'humming': {'enabled': False},
            'validation': {'generation_samples': 1, 'full_generation_every': 2}})
    state = TrainingPipeline(build_cl_runtime()).run(config)
    assert 'subset_chord_on_generated_note_f1' in state.history[0]['validation']
    assert 'subset_chord_off_generated_note_f1' in state.history[0]['validation']
    assert state.history[0]['validation_generation']['samples'] == 1
    assert state.history[1]['validation_generation']['scope'] == 'full'
    assert state.history[1]['validation_generation']['samples'] == 2
    valid = evaluate(build_cl_runtime(), config, config.output_dir/'last.pt', 'validation')
    assert valid == state.history[-1]['validation']
    test = evaluate(build_cl_runtime(), config, config.output_dir/'last.pt', 'test')
    assert 'chord_on_generated_note_f1' in test and 'chord_off_generated_note_f1' in test
    # Prevent silently evaluating on-mode with chords disabled in the data config.
    disabled = replace(config, adapter_options={**config.adapter_options, 'chords': {'enabled': False}})
    with pytest.raises(PipelineError, match='effective_chords'):
        evaluate(build_cl_runtime(), disabled, config.output_dir/'last.pt', 'test')


@pytest.mark.parametrize('values', [{'enabled': 1}, {'dropout': -.1}, {'dropout': 1.1},
    {'dropout': float('nan')}, {'dropout': True}, {'resolution': 4}, []])
def test_invalid_chord_config_rejected(values):
    with pytest.raises(PipelineError, match='chords'):
        ChordConfig.from_options({'chords': values})


def test_old_no_chord_checkpoint_resumes_with_explicit_disabled_option(tmp_path):
    torch = pytest.importorskip('torch')
    from hum2edit.adapters.checkpoints import TorchCheckpoints, read_checkpoint
    from test_numerical_training import engine as old_engine, tokens
    before, config = old_engine(tmp_path)
    raw = Batch((tokens(),), 1)
    before.train_step(raw)
    path = tmp_path/'legacy_no_chord.pt'
    store = TorchCheckpoints()
    store.save(path, before, config, TrainingState(epoch=1))
    # Emulate a checkpoint written before NetworkConfig had chord_condition.
    saved = read_checkpoint(path)
    saved['network_config'].pop('chord_condition')
    saved['metadata']['network'].pop('chord_condition')
    torch.save(saved, path)
    expected = before.train_step(raw)
    disabled = replace(config, adapter_options={**config.adapter_options,
                       'chords': {'enabled': False, 'dropout': .15}})
    resumed = trainer(disabled)
    store.restore(path, resumed, disabled)
    assert resumed.train_step(raw) == expected
    for key, value in before.model.network.state_dict().items():
        torch.testing.assert_close(value, resumed.model.network.state_dict()[key], atol=0, rtol=0)


def test_original_pop909_rejects_unsupported_chord_source(tmp_path):
    from hum2edit.adapters.datasets import Pop909DataModule
    with pytest.raises(PipelineError, match='require POP909-CL'):
        Pop909DataModule().prepare(trainer_config(tmp_path))
