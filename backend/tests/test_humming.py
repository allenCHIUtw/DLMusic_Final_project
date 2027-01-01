from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from hum2edit.adapters.context import TrackMelodyExtractor
from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.humming import (DEFAULT_THETA, JointMidiAugmenter, ParametricHummingBuilder,
                                      clean_melody_tokens, condition_features, load_theta)
from hum2edit.adapters.tokenizer import GridTokenizer, PR_SPEC, ROLL_SPEC
from hum2edit.cli import load_config
from hum2edit.domain import (Batch, ChordCondition, ChordSpan, HummingCondition, Melody,
                            MusicContext, Note, NoteTie, PipelineError, Segment, TrackRole,
                            TrainingConfig, TrainingExample)
from hum2edit.training import DiagramBatchBuilder


def sample():
    roles = tuple(TrackRole(i, r) for i, r in enumerate(('MELODY', 'BRIDGE', 'PIANO')))
    tie = NoteTie(60, 0, 0)
    context = MusicContext((Note(60, 0, 4, 80),), (Note(60, 8, 4, 80),), 4, 8,
                           ties_before=(tie,), ties_after=(tie,), window_ties_in=(tie,),
                           window_ties_out=(tie,), track_roles=roles, window_start=0, window_end=12)
    target = Segment((Note(60, 0, 1, 80), Note(64, 1, 1, 90), Note(67, 2, 2, 100),
                      Note(40, 0, 4, 70, 2, 2)), 4, (tie,), (NoteTie(67, 0, 0),), roles)
    return TrainingExample(context, target, sample_id='stable')


def melody():
    return TrackMelodyExtractor().extract(sample().target)


def test_continuous_pitch_is_preserved_by_both_codecs():
    trace = HummingCondition((60.125, 60.375, None, 62.25) * 4, (True, False, False, True) * 4, 4)
    codec = GridTokenizer()
    outputs = [codec.encode_training(sample(), trace, spec).condition.values.humming for spec in (PR_SPEC, ROLL_SPEC)]
    np.testing.assert_array_equal(*outputs)
    assert outputs[0][16, 0] == pytest.approx(60.125 - 60.375)
    assert not outputs[0][:16].any() and not outputs[0][32:].any()
    assert np.isfinite(outputs[0]).all()


def test_clean_simulation_preserves_ties_and_shared_monophonic_choice():
    m = Melody((Note(70, 0, 1, 80), Note(60, 0, 2, 80), Note(64, .5, .5, 80)),
               4, (NoteTie(70, 0, 0),))
    tokens, lead = clean_melody_tokens(m)
    assert lead is None and tokens[0] == 60  # actual attack beats carry
    builder = ParametricHummingBuilder(evaluation_sigma=0)
    trace = builder.build(melody(), split='validation', seed=2)
    features = condition_features(trace)
    assert features[0, 1] and not features[0, 2]  # inherited HOLD, no reattack
    expected = GridTokenizer().encode(sample().context, melody(), PR_SPEC).values.humming[16:32]
    np.testing.assert_allclose(features, expected, atol=1e-6)


def test_empty_and_all_unvoiced_conditions_are_finite_without_resampling(tmp_path):
    builder = ParametricHummingBuilder()
    empty = builder.build(Melody((), 4), split='validation', seed=1)
    assert not condition_features(empty).any()
    path = tmp_path / 'fit.json'
    path.write_text(json.dumps({'theta': {'unvoiced': 1}}))
    builder.configure({'fit_path': path})
    trace = builder.build(melody(), split='validation', seed=1)
    assert all(p is None for p in trace.pitch)
    assert not condition_features(trace).any()


def test_fit_json_supports_pr_shape_and_defaults_and_provenance(tmp_path):
    path = tmp_path / 'fit.json'
    path.write_text(json.dumps({'theta': {'note': .77}, 'fit_split': 'TRAIN', 'sigma_star': .8}))
    theta, digest = load_theta(path)
    assert theta['note'] == .77 and theta['tune'] == DEFAULT_THETA['tune'] and len(digest) == 64
    b = ParametricHummingBuilder(fit_path=path)
    trace = b.build(melody(), split='validation', seed=5)
    assert trace.parameter_sha256 == digest and trace.parameter_source == 'external-theta'
    assert trace.sigma == 1  # sigma_star is not implicitly enabled
    path.write_text(json.dumps({'within': .2}))
    assert load_theta(path)[0]['within'] == .2


@pytest.mark.parametrize('value', [{'note': -1}, {'note': float('nan')}, {'drop': 1.1},
                                  {'unknown': 1}, {'transpose': 1.5}, {'drift_steps': True},
                                  {'theta': {}, 'fit_split': 'TEST'}, {'theta': [], 'split': 'TRAIN'}])
def test_invalid_theta_is_rejected(tmp_path, value):
    path = tmp_path / 'fit.json'; path.write_text(json.dumps(value))
    with pytest.raises(PipelineError):
        load_theta(path)


def test_joint_augmentation_transposes_all_notes_ties_and_future_chords():
    original = sample()
    chords = ChordCondition((ChordSpan(4, 6, 11, 'maj', 9, 'min'), ChordSpan(6, 8, None, 'N')), 'abs', 'user')
    original = replace(original, context=replace(original.context, chord_condition=chords))
    result = JointMidiAugmenter(transpose=[2, 2], velocity_scale=[1.2, 1.2]).augment(original, 0)
    assert len(result.target.notes) == len(original.target.notes)
    assert [n.pitch for n in result.target.notes] == [n.pitch + 2 for n in original.target.notes]
    assert result.context.before[0].velocity == 96
    for name in ('ties_before', 'ties_after', 'window_ties_in', 'window_ties_out'):
        assert getattr(result.context, name)[0].pitch == 62
    assert result.target.ties_in[0].pitch == 62 and result.target.ties_out[0].pitch == 69
    c, nc = result.context.chord_condition.spans
    assert c.root == 1 and c.tonic == 11 and nc.root is None
    assert result.sample_id == original.sample_id and original.target.notes[0].pitch == 60


def test_range_check_includes_high_accompaniment_and_boundary_ties():
    e = sample()
    e = replace(e, target=replace(e.target, notes=e.target.notes + (Note(127, 0, 1, 80, 2, 2),)))
    augmenter = JointMidiAugmenter(transpose=[0, 6])
    for seed in range(10):
        result = augmenter.augment(e, seed)
        assert len(result.target.notes) == len(e.target.notes)
        assert [n.pitch for n in result.target.notes] == [n.pitch for n in e.target.notes]
    with pytest.raises(PipelineError, match='No legal'):
        JointMidiAugmenter(transpose=[1, 1]).augment(e, 0)
    e = replace(sample(), context=replace(sample().context, window_ties_out=(NoteTie(127, 0, 0),)))
    with pytest.raises(PipelineError, match='No legal'):
        JointMidiAugmenter(transpose=[1, 1]).augment(e, 0)


def test_real_builder_reproducible_across_representations_batch_order_and_eval_seeds(tmp_path):
    runtime = build_runtime()
    config = TrainingConfig(tmp_path, tmp_path / 'out', adapter_options={'evaluation_seed': 7})
    runtime.batch_builder.configure(config)
    def encode(spec, split='validation', seed=1, epoch=0, index=0, examples=None):
        return runtime.batch_builder.build(Batch(examples or (sample(),), 1), split=split, seed=seed,
                                           epoch=epoch, batch_index=index, spec=spec).payload
    a = encode(PR_SPEC)[0]; b = encode(ROLL_SPEC, seed=99, epoch=20, index=9)[0]
    np.testing.assert_array_equal(a.condition.values.humming, b.condition.values.humming)
    assert a.humming_metadata == b.humming_metadata
    assert not np.array_equal(encode(PR_SPEC, 'train', epoch=1)[0].condition.values.humming,
                              encode(PR_SPEC, 'train', epoch=2)[0].condition.values.humming)
    others = replace(sample(), sample_id='other')
    grouped = encode(PR_SPEC, examples=(others, sample()))[1]
    np.testing.assert_array_equal(a.condition.values.humming, grouped.condition.values.humming)
    # augmentation random stream must not affect the simulator seed.
    runtime.midi_augmenter.configure({'transpose': [0, 0], 'velocity_scale': [1, 1]})
    c = encode(PR_SPEC, 'train')[0]
    runtime.batch_builder.midi_augmenter = None
    d = encode(PR_SPEC, 'train')[0]
    np.testing.assert_array_equal(c.condition.values.humming, d.condition.values.humming)


def test_config_relative_fit_path_reaches_actual_builder(tmp_path):
    fit = tmp_path / 'fit.json'; fit.write_text(json.dumps({'theta': {'note': .9}}))
    cfg = tmp_path / 'config.json'
    cfg.write_text(json.dumps({'training': {'data_root': '.', 'output_dir': 'out',
                               'adapter_options': {'humming': {'fit_path': 'fit.json', 'evaluation_sigma': .4}}}}))
    _, config = load_config(cfg)
    runtime = build_runtime(); runtime.batch_builder.configure(config)
    noise = runtime.humming_condition_builder
    assert noise.theta['note'] == .9 and noise.evaluation_sigma == .4
    assert config.adapter_options['humming']['fit_path'] == fit


@pytest.mark.parametrize('kwargs', [dict(pitch=(float('nan'),) * 16), dict(onset=(True,) * 16), dict(duration=3)])
def test_invalid_continuous_contract(kwargs):
    base = dict(pitch=(None,) * 16, onset=(False,) * 16, duration=4)
    base.update(kwargs)
    with pytest.raises(ValueError):
        HummingCondition(**base)


def test_augmentation_and_noise_can_be_disabled_independently():
    e = sample()
    assert JointMidiAugmenter(enabled=False).augment(e, 0) is e
    trace = ParametricHummingBuilder(enabled=False).build(melody(), split='train', seed=0)
    assert trace.sigma == 0 and trace.source == 'clean-grid-v1'
    expected = GridTokenizer().encode(e.context, melody(), PR_SPEC).values.humming[16:32]
    np.testing.assert_allclose(condition_features(trace), expected)


def test_high_sigma_never_inverts_intervals(tmp_path):
    theta = {k: 0 for k in DEFAULT_THETA}
    theta.update(compress=.8, drift_steps=32)
    fit = tmp_path / 'fit.json'; fit.write_text(json.dumps(theta))
    trace = ParametricHummingBuilder(fit_path=fit, evaluation_sigma=10).build(melody(), split='test', seed=0)
    assert len(set(p for p in trace.pitch if p is not None)) == 1
