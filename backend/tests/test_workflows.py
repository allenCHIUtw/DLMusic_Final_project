"""Application contracts tested with substitutes, never fake production inference."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hum2edit.cli import main
from hum2edit.domain import (BarRange, Batch, DatasetSplits, Encoded, InferenceRequest, Melody,
                             MidiDocument, ModelSpec, ModulesUnavailable, MusicContext, Note,
                             PipelineError, Segment, TrainingConfig)
from hum2edit.runtime import Runtime
from hum2edit.workflows import InferencePipeline, TrainingPipeline, aggregate, evaluate


class Substitutes:
    def __init__(self):
        self.calls = []
        self.spec = ModelSpec()
        self.source = MidiDocument((Note(60, 0, 1, 80), Note(67, 8, 1, 80)), (0, 4, 8, 12))
        self.result = replace(self.source, notes=self.source.notes + (Note(62, 4, 1, 80),))
        self.splits = DatasetSplits(("pop:train",), ("pop:validation",), ("pop:test",))
        self.states = {}
        self.validation_index = 0
        self.reject = False

    def runtime(self):
        runtime = Runtime(**{name: self for name in Runtime.__dataclass_fields__})
        runtime.batch_builder = SimpleNamespace(build=self.build_batch)
        return runtime

    def read(self, path):
        self.calls.append("read")
        return self.result if path.name == "result.mid" else self.source

    def write(self, document, path):
        self.calls.append("write")
        path.write_bytes(b"MThd-substitute")

    def build(self, source, bars):
        self.calls.append("context")
        return MusicContext((source.notes[0],), (source.notes[1],), 4, 8)

    def transcribe(self, path):
        self.calls.append("transcribe")
        return self.source

    def align(self, humming, context):
        self.calls.append("align")
        return Melody((Note(62, 0, 1, 80),), 4)

    def encode(self, context, melody, spec):
        self.calls.append("encode")
        assert not hasattr(context, "target")
        return Encoded((1, 2), (True, True), spec)

    def generate(self, condition, checkpoint, seed):
        self.calls.append("generate")
        return condition

    def decode(self, generated, duration):
        self.calls.append("decode")
        return Segment((Note(62, 0, 1, 80),), duration)

    def merge(self, source, context, segment):
        self.calls.append("merge")
        return self.result

    def validate(self, source, result, context):
        self.calls.append("integrity")
        if self.reject:
            raise PipelineError("Changed external note tail")

    def prepare(self, config):
        self.calls.append("prepare")
        return self.splits

    def batches(self, split, epoch, seed):
        self.calls.append((split, epoch, seed))
        return [Batch("payload", 2)]

    def build_batch(self, batch, **kwargs):
        self.calls.append(("build_batch", kwargs["split"], kwargs["epoch"], kwargs["batch_index"]))
        return batch

    def initialize(self, config, model, losses):
        assert model is self and losses is self
        self.calls.append("initialize")
        self.validation_index = 0

    def train_step(self, batch):
        return {"loss": 1.0}

    def validation_step(self, batch):
        score = [4.0, 2.0, 3.0, 4.0, 5.0][self.validation_index]
        self.validation_index += 1
        return {"loss": score}

    def save(self, path, engine, config, state):
        self.calls.append((path.name, state.epoch))
        self.states[path] = state
        path.write_bytes(b"substitute-state")

    def restore(self, path, engine, config):
        self.validation_index = self.states[path].epoch
        return self.states[path]

    def evaluate(self, data, batch_builder, model, checkpoint, split, seed, spec):
        assert model is self and callable(batch_builder.build)
        self.calls.append(("evaluate", split))
        return {"note_f1": .75}


@pytest.fixture
def inference_request(tmp_path):
    for name in ("source.mid", "humming.mid", "checkpoint.pt"):
        (tmp_path / name).write_bytes(b"fixture")
    return InferenceRequest(tmp_path / "source.mid", tmp_path / "humming.mid", tmp_path / "out.mid",
                            BarRange(1, 2), tmp_path / "checkpoint.pt")


def test_inference_runs_shared_workflow_and_checks_serialized_output(inference_request):
    adapters = Substitutes()
    assert InferencePipeline(adapters.runtime()).run(inference_request) == inference_request.output
    assert inference_request.output.read_bytes() == b"MThd-substitute"
    assert adapters.calls == ["read", "context", "read", "align", "encode", "generate", "decode",
                              "merge", "integrity", "write", "read", "integrity"]


def test_audio_requires_transcriber_and_midi_bypasses_it(inference_request):
    adapters = Substitutes()
    runtime = adapters.runtime()
    runtime.humming_transcriber = None
    with pytest.raises(ModulesUnavailable, match="humming_transcriber"):
        InferencePipeline(runtime).run(replace(inference_request, humming_kind="audio"))
    assert adapters.calls == []
    InferencePipeline(adapters.runtime()).run(replace(inference_request, humming_kind="audio"))
    assert "transcribe" in adapters.calls


def test_integrity_failure_does_not_publish_an_artifact(inference_request):
    adapters = Substitutes()
    adapters.reject = True
    with pytest.raises(PipelineError, match="external note tail"):
        InferencePipeline(adapters.runtime()).run(inference_request)
    assert not inference_request.output.exists()
    assert "write" not in adapters.calls


def test_missing_modules_fail_before_any_files_are_created(inference_request):
    with pytest.raises(ModulesUnavailable) as error:
        InferencePipeline(Runtime()).run(inference_request)
    assert "model" in error.value.modules and "integrity" in error.value.modules
    assert not inference_request.output.exists()


def test_target_leakage_and_output_overwrite_are_rejected(inference_request):
    with pytest.raises(ValueError, match="leaks"):
        MusicContext((Note(60, 3, 2, 80),), (), 4, 8)
    with pytest.raises(ValueError, match="overwrite"):
        replace(inference_request, output=inference_request.source)
    inference_request.output.write_bytes(b"existing")
    with pytest.raises(PipelineError, match="already exists"):
        InferencePipeline(Substitutes().runtime()).run(inference_request)
    assert inference_request.output.read_bytes() == b"existing"


def test_bad_model_spec_and_out_of_range_notes_fail(inference_request):
    adapters = Substitutes()
    adapters.generate = lambda condition, checkpoint, seed: replace(condition, spec=ModelSpec("other", "other"))
    with pytest.raises(PipelineError, match="ModelSpec"):
        InferencePipeline(adapters.runtime()).run(inference_request)
    adapters = Substitutes()
    adapters.decode = lambda generated, duration: Segment((Note(60, 3, 2, 80),), duration)
    with pytest.raises(PipelineError, match="exceed"):
        InferencePipeline(adapters.runtime()).run(inference_request)


def test_training_early_stopping_best_checkpoint_and_fixed_validation(tmp_path, capsys):
    adapters = Substitutes()
    config = TrainingConfig(tmp_path, tmp_path / "run", epochs=10, patience=2)
    state = TrainingPipeline(adapters.runtime()).run(config)
    assert (state.epoch, state.best, state.bad_epochs) == (4, 2., 2)
    assert [c for c in adapters.calls if isinstance(c, tuple) and c[0] == "best.pt"] == [("best.pt", 1), ("best.pt", 2)]
    assert [c for c in adapters.calls if isinstance(c, tuple) and c[0] == "validation"] == [("validation", 0, 0)] * 4
    assert not any(isinstance(c, tuple) and c[0] == "test" for c in adapters.calls)
    assert (config.output_dir / "history.json").exists()
    output = capsys.readouterr()
    assert output.out == ''
    assert 'Epoch 1/10 train: starting' in output.err
    assert 'batch=1 samples=2 loss=1.000000' in output.err
    assert 'Epoch 4/10 validation' in output.err
    assert 'saved best.pt, last.pt' in output.err
    assert 'patience=2/2' in output.err
    assert 'Training complete: early stopping' in output.err


def test_progress_preserves_weighted_metrics_and_reports_final_partial_interval(capsys):
    batches = [Batch({'loss': 1.}, 2), Batch({'loss': 4.}, 1)]
    assert aggregate(batches, lambda b: b.payload, progress='train') == {'loss': 2.}
    output = capsys.readouterr()
    assert output.out == ''
    assert 'complete batches=2 samples=3' in output.err
    assert 'loss=2.000000' in output.err


def test_resume_continues_history_and_stopping_state(tmp_path):
    adapters = Substitutes()
    config = TrainingConfig(tmp_path, tmp_path / "run", epochs=2, patience=2)
    TrainingPipeline(adapters.runtime()).run(config)
    state = TrainingPipeline(adapters.runtime()).run(replace(config, epochs=5, resume=config.output_dir / "last.pt"))
    assert state.epoch == 4 and len(state.history) == 4 and state.best == 2.


def test_validation_subset_is_fixed_across_epochs_and_batch_sizes(tmp_path):
    adapters=Substitutes()
    seen=[]
    samples=tuple(SimpleNamespace(sample_id=f'sample-{i}') for i in range(11))
    def batches(split, epoch, seed):
        for start in range(0,len(samples),3):
            payload=samples[start:start+3]
            yield Batch(payload,len(payload))
    adapters.batches=batches
    adapters.validation_loss_step=lambda batch: {'loss':2., 'all_mask_loss':3.}
    def generate(batch):
        seen.extend(s.sample_id for s in batch.payload)
        return {'generated_note_f1':.5}
    adapters.generation_step=generate
    config=TrainingConfig(tmp_path,tmp_path/'run',epochs=10,adapter_options={
        'batch_size':3,'validation':{'generation_samples':4,'full_generation_every':5}})
    pipeline=TrainingPipeline(adapters.runtime())
    metrics,scope=pipeline._validation(config,1)
    assert metrics=={'loss':2.,'all_mask_loss':3.,'subset_generated_note_f1':.5}
    assert scope['samples']==4 and scope['total_samples']==11
    assert len(seen)==4 and seen==scope['sample_ids']
    _,again=pipeline._validation(config,2)
    assert again==scope
    adapters.batches=lambda *args: [Batch(samples,len(samples))]
    _,rebatched=pipeline._validation(replace(config,adapter_options={
        **config.adapter_options,'batch_size':7}),3)
    assert rebatched==scope
    adapters.validation_step=lambda batch: {'loss':2.,'generated_note_f1':.25}
    full,full_scope=pipeline._validation(config,5)
    assert full=={'loss':2.,'generated_note_f1':.25}
    assert full_scope=={'scope':'full','samples':11}
    _,selection_scope=pipeline._validation(replace(config,selection_metric='generated_note_f1'),1)
    assert selection_scope['scope']=='full'


@pytest.mark.parametrize('policy', [[], {'generation_samples':0}, {'full_generation_every':True}, {'unknown':5}])
def test_invalid_validation_policy_fails_before_training(tmp_path,policy):
    adapters=Substitutes()
    config=TrainingConfig(tmp_path,tmp_path/'run',adapter_options={'validation':policy})
    with pytest.raises(PipelineError,match='validation requires'):
        TrainingPipeline(adapters.runtime()).run(config)
    assert adapters.calls==[]


def test_overlapping_splits_fail_before_training(tmp_path):
    adapters = Substitutes()
    adapters.splits = DatasetSplits(("song",), ("song",), ("test",))
    with pytest.raises(PipelineError, match="overlap"):
        TrainingPipeline(adapters.runtime()).run(TrainingConfig(tmp_path, tmp_path / "run"))
    assert "initialize" not in adapters.calls and not (tmp_path / "run").exists()


def test_metrics_are_weighted_and_nonfinite_values_fail():
    assert aggregate([Batch(0., 1), Batch(4., 3)], lambda b: {"loss": b.payload}) == {"loss": 3.}
    with pytest.raises(PipelineError, match="nonfinite"):
        aggregate([Batch(None, 1)], lambda b: {"loss": float("nan")})


def test_evaluation_uses_explicit_split(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    adapters = Substitutes()
    result = evaluate(adapters.runtime(), TrainingConfig(tmp_path, tmp_path / "run"), checkpoint, "test")
    assert result == {"note_f1": .75} and ("evaluate", "test") in adapters.calls


def test_cli_dry_run_never_imports_factory_and_missing_modules_are_errors(capsys):
    assert main(["train", "--dry-run", "--factory", "does_not_exist:factory"]) == 0
    assert '"executed": false' in capsys.readouterr().out
    assert main(["train"]) == 2
    assert "ModulesUnavailable" in capsys.readouterr().err


def test_training_builds_conditions_before_engine_steps(tmp_path):
    adapters = Substitutes()
    def step(batch):
        assert adapters.calls[-1] == ("build_batch", "train", 1, 0)
        return {"loss": 1.0}
    adapters.train_step = step
    TrainingPipeline(adapters.runtime()).run(TrainingConfig(tmp_path, tmp_path / "run", epochs=1))
    assert ("build_batch", "validation", 0, 0) in adapters.calls


def test_checkpoint_architecture_mismatch_is_rejected(inference_request):
    adapters = Substitutes()
    adapters.generate = lambda condition, checkpoint, seed: replace(
        condition, spec=replace(condition.spec, architecture="encoder-decoder-v1"))
    with pytest.raises(PipelineError, match="ModelSpec"):
        InferencePipeline(adapters.runtime()).run(inference_request)


def test_default_config_and_api_use_bidirectional_masked_model():
    from hum2edit.cli import load_config
    from pipeline_api import create_router
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    expected = ModelSpec("grid16-four-stream-v2", "masked-prediction", "v3-ah-bidirectional")
    spec, config = load_config(Path(__file__).resolve().parents[1] / "configs" / "pipeline.json")
    assert ModelSpec() == spec == config.spec == expected
    app = FastAPI()
    app.include_router(create_router(Runtime, None))
    with TestClient(app) as client:
        status = client.get("/api/pipeline/status").json()
    assert {key: status[key] for key in ("representation", "decoding", "architecture")} == {
        "representation": expected.representation,
        "decoding": expected.decoding,
        "architecture": expected.architecture,
    }


def test_training_uses_runtime_assembled_diagram_builder(tmp_path):
    from hum2edit.domain import TrainingExample
    from hum2edit.training import DiagramBatchBuilder

    adapters = Substitutes()
    calls = []
    sample = TrainingExample(MusicContext((), (), 4, 8), Segment((Note(60, 0, 1, 80),), 4))
    def augment(example, seed):
        calls.append("augment")
        return replace(example, target=Segment((Note(62, 0, 1, 80),), 4))
    def extract(target):
        calls.append(("extract", target.notes[0].pitch))
        return Melody(target.notes, target.duration)
    def condition(melody, **kwargs):
        calls.append("condition")
        return melody
    def encode(example, humming, spec):
        calls.append("encode")
        return humming.notes[0].pitch
    def step(batch):
        calls.append(("step", batch.payload))
        return {"loss": 1.0}
    adapters.batches = lambda split, epoch, seed: [Batch((sample,), 1)]
    adapters.train_step = adapters.validation_step = step
    runtime = Runtime(
        data=adapters, trainer=adapters, model=adapters, loss_composer=adapters,
        checkpoints=adapters, tokenizer=SimpleNamespace(encode_training=encode),
        melody_extractor=SimpleNamespace(extract=extract),
        humming_condition_builder=SimpleNamespace(build=condition),
        midi_augmenter=SimpleNamespace(augment=augment),
    )
    assert isinstance(runtime.batch_builder, DiagramBatchBuilder)
    TrainingPipeline(runtime).run(TrainingConfig(tmp_path, tmp_path / "run", epochs=1))
    assert calls == ["augment", ("extract", 62), "condition", "encode", ("step", (62,)),
                     ("extract", 60), "condition", "encode", ("step", (60,))]


def test_runtime_requires_real_dependencies_and_preserves_custom_builder():
    from hum2edit.training import DiagramBatchBuilder

    runtime = Runtime(tokenizer=object(), melody_extractor=object())
    assert runtime.batch_builder is None
    assert "batch_builder" in runtime.missing("train")
    runtime.humming_condition_builder = object()
    # Deferred injection is assembled before the workflow checks other missing modules.
    with pytest.raises(ModulesUnavailable):
        runtime.require("train")
    assert isinstance(runtime.batch_builder, DiagramBatchBuilder)
    custom = object()
    runtime = Runtime(batch_builder=custom, tokenizer=object(), melody_extractor=object(),
                      humming_condition_builder=object())
    assert runtime.batch_builder is custom
