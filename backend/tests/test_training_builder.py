from dataclasses import replace
from types import SimpleNamespace

import pytest

from hum2edit.domain import (Batch, Melody, ModelSpec, MusicContext, Note, PipelineError,
                             Segment, TrainingExample)
from hum2edit.training import DiagramBatchBuilder


def example(source="pop909"):
    target = Segment((Note(60, 0, 1, 80),), 4)
    return TrainingExample(MusicContext((), (), 4, 8), target, source,
                           Melody(target.notes, 4) if source == "humtrans" else None)


def builder(calls):
    def augment(sample, seed):
        calls.append(("augment", seed))
        return replace(sample, target=replace(sample.target, notes=(Note(62, 0, 1, 80),)))
    def extract(target):
        calls.append(("melody", target.notes[0].pitch))
        return Melody(target.notes, target.duration)
    def humming(melody, **kwargs):
        calls.append(("humming", kwargs["split"], kwargs["seed"]))
        return melody
    def encode(sample, condition, spec):
        calls.append(("encode", sample.source, condition.notes[0].pitch))
        return sample, condition
    return DiagramBatchBuilder(SimpleNamespace(extract=extract), SimpleNamespace(build=humming),
                               SimpleNamespace(encode_training=encode), SimpleNamespace(augment=augment))


def build(adapter, samples, split="train", epoch=1, batch_index=0):
    return adapter.build(Batch(samples, 2), split=split, epoch=epoch, seed=42,
                         batch_index=batch_index, spec=ModelSpec())


def test_joint_augmentation_precedes_melody_and_humming():
    calls = []
    output = build(builder(calls), (example(),))
    assert [c[0] for c in calls] == ["augment", "melody", "humming", "encode"]
    assert calls[1] == ("melody", 62) and calls[-1] == ("encode", "pop909", 62)
    assert output.weight == 2


def test_real_humming_evaluation_bypasses_midi_augmentation_and_simulation():
    calls = []
    sample = example("humtrans")
    output = build(builder(calls), (sample,), split="validation")
    assert calls == [("encode", "humtrans", 60)]
    assert output.payload[0][1] is sample.real_humming


@pytest.mark.parametrize("split", ["validation", "test"])
def test_evaluation_never_augments_and_uses_stable_condition_seeds(split):
    calls = []
    adapter = builder(calls)
    build(adapter, (example(),), split=split, epoch=1)
    first = calls.copy()
    calls.clear()
    build(adapter, (example(),), split=split, epoch=99)
    assert calls == first
    assert all(c[0] != "augment" for c in calls)
    assert calls[-1] == ("encode", "pop909", 60)


def test_training_seeds_vary_across_epoch_and_batch():
    calls = []
    adapter = builder(calls)
    for epoch, index in ((1, 0), (2, 0), (1, 1)):
        build(adapter, (example(),), epoch=epoch, batch_index=index)
    assert len({c[1] for c in calls if c[0] == "augment"}) == 3


def test_invalid_source_and_unaligned_real_humming_are_rejected():
    with pytest.raises(ValueError, match="HumTrans"):
        replace(example(), source="humtrans")
    with pytest.raises(ValueError, match="duration"):
        replace(example("humtrans"), real_humming=Melody((), 8))


def test_augmentation_cannot_change_source_and_humming_cannot_exceed_gap():
    adapter = builder([])
    adapter.midi_augmenter = SimpleNamespace(augment=lambda e, seed: example("humtrans"))
    with pytest.raises(PipelineError, match="source role"):
        build(adapter, (example(),))
    adapter.midi_augmenter = None
    adapter.humming_condition_builder = SimpleNamespace(build=lambda m, **kw: Melody((), 8))
    with pytest.raises(PipelineError, match="wrong duration"):
        build(adapter, (example(),))


@pytest.mark.parametrize("mixed", [False, True])
def test_real_humming_cannot_enter_supervised_training(mixed):
    calls = []
    samples = (example(), example("humtrans")) if mixed else (example("humtrans"),)
    with pytest.raises(PipelineError, match="evaluation-only"):
        build(builder(calls), samples)
    assert calls == []


def test_identified_samples_keep_condition_seed_when_batch_layout_changes():
    calls = []
    adapter = builder(calls)
    sample = replace(example(), sample_id='pop909:001:bar0:gap2+2', song_id='001', group_id='001')
    build(adapter, (sample,), batch_index=0)
    first = next(c[1] for c in calls if c[0] == 'augment')
    calls.clear()
    build(adapter, (sample,), batch_index=99)
    assert next(c[1] for c in calls if c[0] == 'augment') == first
