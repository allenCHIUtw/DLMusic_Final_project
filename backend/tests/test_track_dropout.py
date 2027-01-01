"""Train-only whole-role silence, including B labels and all boundary ties."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from hum2edit.adapters.context import BeatContextBuilder
from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.humming import JointMidiAugmenter
from hum2edit.adapters.tokenizer import OFF, REST, PR_SPEC, ROLL_SPEC
from hum2edit.domain import (BarRange, Batch, MidiDocument, Note, NoteTie, PipelineError,
                            TrackRole, TrainingConfig, TrainingExample)


def example():
    # Deliberately use physical track IDs that differ from role-slot indices.
    roles = (TrackRole(3, 'MELODY'), TrackRole(5, 'BRIDGE'), TrackRole(8, 'PIANO'))
    notes = tuple(Note(pitch, 0, 12, 80, role.track, channel)
                  for role, pitch, channel in zip(roles, (72, 54, 64), (0, 1, 2)))
    document = MidiDocument(notes, (0, 4, 8, 12), track_roles=roles)
    builder = BeatContextBuilder()
    context = builder.build(document, BarRange(1, 2))
    ties = tuple(NoteTie.of(note) for note in notes)
    context = replace(context, window_ties_in=ties, window_ties_out=ties)
    return TrainingExample(context, builder.target(document, BarRange(1, 2)), sample_id='dropout')


def all_fields(sample):
    return (sample.context.before, sample.context.after, sample.context.ties_before,
            sample.context.ties_after, sample.context.window_ties_in, sample.context.window_ties_out,
            sample.target.notes, sample.target.ties_in, sample.target.ties_out)


@pytest.mark.parametrize('name,removed', [('bridge', {5}), ('piano', {8}), ('both', {5, 8})])
def test_dropout_empties_abc_targets_and_every_tie_but_retains_roles(name, removed):
    original = example()
    result = JointMidiAugmenter(transpose=[0, 0], velocity_scale=[1, 1],
                                track_dropout={name: 1}).augment(original, 0)
    for before, after in zip(all_fields(original), all_fields(result)):
        assert after == tuple(note for note in before if note.track not in removed)
        assert any(note.track == 3 for note in after)
    assert result.context.track_roles == result.target.track_roles == original.target.track_roles
    assert result.context.start == original.context.start and result.context.end == original.context.end
    assert result.target.duration == original.target.duration
    assert original.target.notes and len(original.target.notes) == 3


def build(tmp_path, sample, spec, dropout, *, split='train', mode='token', seed=0, epoch=1):
    runtime = build_runtime()
    config = TrainingConfig(tmp_path, tmp_path/'unused', spec=spec, adapter_options={
        'augmentation': {'transpose': [6, 6], 'velocity_scale': [1, 1],
                         'track_dropout': dropout, 'mode': mode},
        'humming': {'enabled': False}})
    runtime.batch_builder.configure(config)
    return runtime.batch_builder.build(Batch((sample,), 1), split=split, epoch=epoch,
                                       seed=seed, batch_index=0, spec=spec).payload[0]


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
@pytest.mark.parametrize('mode', ['token', 'retok'])
@pytest.mark.parametrize('name,removed', [('bridge', {5}), ('piano', {8}), ('both', {5, 8})])
def test_tokenization_matches_explicit_silence_with_supervised_empty_b(tmp_path, spec, mode, name, removed):
    original = example()
    dropped = build(tmp_path, original, spec, {name: 1}, mode=mode)
    reference = build(tmp_path, JointMidiAugmenter._without_tracks(original, removed), spec, {}, mode=mode)
    np.testing.assert_array_equal(dropped.labels, reference.labels)
    np.testing.assert_array_equal(dropped.condition.values.music, reference.condition.values.music)
    np.testing.assert_array_equal(dropped.condition.values.humming, reference.condition.values.humming)
    assert all(dropped.condition.values.layout.known_roles)
    target = dropped.condition.values.target_mask
    if spec == ROLL_SPEC:
        for slot in (1, 2):
            if original.target.track_roles[slot].track in removed:
                assert np.all(dropped.labels[target, slot, :, 0] == OFF)
                assert dropped.supervision_mask[target, slot, :, 0].all()
                assert not dropped.supervision_mask[target, slot, :, 1].any()
    elif name == 'both':
        assert np.all(dropped.labels[target, 1] == REST)
        assert np.all(dropped.labels[target, 2] == 0)
        assert dropped.supervision_mask[target, 1:3].all()


@pytest.mark.parametrize('split', ['validation', 'test'])
@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_evaluation_preserves_complete_targets_despite_training_dropout(tmp_path, split, spec):
    original = example()
    dropped = build(tmp_path, original, spec, {'both': 1}, split=split)
    reference = build(tmp_path, original, spec, {}, split=split, seed=99, epoch=20)
    np.testing.assert_array_equal(dropped.labels, reference.labels)
    np.testing.assert_array_equal(dropped.condition.values.music, reference.condition.values.music)
    np.testing.assert_array_equal(dropped.condition.values.humming, reference.condition.values.humming)


def test_reproducible_mutually_exclusive_sampling_and_disable_switch():
    original = example()
    augmenter = JointMidiAugmenter(transpose=[0, 0], velocity_scale=[1, 1],
                                   track_dropout={'bridge': .1, 'piano': .1, 'both': .1})
    counts = Counter()
    for seed in range(1000):
        result = augmenter.augment(original, seed)
        key = tuple(note.track for note in result.target.notes)
        counts[key] += 1
        if seed < 10:
            assert result == augmenter.augment(original, seed)
    assert set(counts) == {(3, 5, 8), (3, 8), (3, 5), (3,)}
    for key, fraction in [((3, 5, 8), .7), ((3, 8), .1), ((3, 5), .1), ((3,), .1)]:
        assert abs(counts[key] / 1000 - fraction) < .04
    assert JointMidiAugmenter(enabled=False, track_dropout={'both': 1}).augment(original, 0) is original
    assert 'track_dropout' not in JointMidiAugmenter().policy(PR_SPEC)
    assert augmenter.policy(PR_SPEC)['track_dropout']['scope'] == 'abc-notes-and-ties-v1'


@pytest.mark.parametrize('value', [[], {'unknown': .1}, {'both': -1}, {'bridge': True},
                                  {'piano': float('nan')}, {'both': 1.1}, {'bridge': .8, 'piano': .3}])
def test_invalid_dropout_probabilities_fail_early(value):
    with pytest.raises(PipelineError, match='track_dropout'):
        JointMidiAugmenter(track_dropout=value)
