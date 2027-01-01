"""Complete workflow control flow; numerical and MIDI operations are injected ports."""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import tempfile
from time import monotonic
from typing import Iterable, Mapping

from .domain import Batch, InferenceRequest, PipelineError, TrainingConfig, TrainingState
from .runtime import Runtime
from .progress import report


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            json.dump(value, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)
            f.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class InferencePipeline:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def run(self, request: InferenceRequest) -> Path:
        r = self.runtime
        r.require("infer", audio=request.humming_kind == "audio")
        for path in (request.source, request.humming, request.checkpoint):
            if not path.is_file():
                raise PipelineError(f"Input file not found: {path}")
        if request.output.exists():
            raise PipelineError(f"Output already exists: {request.output}")
        report_path = request.output.with_suffix(request.output.suffix+'.report.json')
        reports = hasattr(r.integrity, 'last_report')
        if reports and report_path.exists():
            raise PipelineError(f'Boundary report already exists: {report_path}')
        source = r.midi.read(request.source)
        if request.bars.end >= len(source.bar_edges):
            raise PipelineError("Selected bar range exceeds source MIDI")
        if hasattr(r.context_builder, 'configure_inference'):
            settings = (r.model.inference_settings(request.checkpoint, request.spec)
                        if hasattr(r.model, 'inference_settings') else {})
            settings['source_roles'] = request.inference_options.get('source_roles', r.context_builder.source_roles)
            r.context_builder.configure_inference(**settings)
        if hasattr(r.midi_merger, 'configure'):
            r.midi_merger.configure(request.inference_options.get('pr_routes', getattr(r.midi_merger, 'pr_routes', None)))
        if hasattr(r.humming_aligner, 'configure'):
            r.humming_aligner.configure(request.inference_options.get('humming_alignment', getattr(r.humming_aligner, 'mode', 'beats')))
        context = r.context_builder.build(source, request.bars)
        if hasattr(r.integrity, 'check_source'):
            r.integrity.check_source(source, context)
        start, end = source.bar_edges[request.bars.start], source.bar_edges[request.bars.end]
        if abs(context.start - start) > 1e-8 or abs(context.end - end) > 1e-8:
            raise PipelineError("Context extractor returned the wrong target interval")
        humming = (r.humming_transcriber.transcribe(request.humming) if request.humming_kind == "audio"
                   else r.midi.read(request.humming))
        melody = r.humming_aligner.align(humming, context)
        duration = end - start
        self._validate_segment(melody, duration)
        condition = r.tokenizer.encode(context, melody, request.spec)
        if condition.spec != request.spec or condition.valid_mask is None:
            raise PipelineError("Tokenizer returned incompatible representation or no validity mask")
        generated = r.model.generate(condition, request.checkpoint, request.seed)
        if generated.spec != request.spec or generated.valid_mask is None:
            raise PipelineError("ConditionalInfillingModel returned an incompatible ModelSpec")
        segment = r.tokenizer.decode(generated, duration)
        self._validate_segment(segment, duration)
        result = r.midi_merger.merge(source, context, segment)
        r.integrity.validate(source, result, context)
        memory_report = getattr(r.integrity, 'last_report', None)
        request.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".hum2edit-", dir=request.output.parent) as folder:
            temporary = Path(folder) / "result.mid"
            r.midi.write(result, temporary)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise PipelineError("MIDI writer produced no output")
            # Validate the serialized artifact as well as the in-memory merge.
            r.integrity.validate(source, r.midi.read(temporary), context)
            report = None
            if reports:
                report = {'source': str(request.source), 'output': str(request.output),
                          'checkpoint': str(request.checkpoint), 'seed': request.seed, 'spec': asdict(request.spec),
                          'model_window_beats': [context.window_start, context.window_end],
                          'alignment': getattr(r.humming_aligner, 'last_report', None),
                          'merge': getattr(r.midi_merger, 'last_report', None),
                          'memory_integrity': memory_report,
                          'serialized_integrity': r.integrity.last_report}
                write_json(Path(folder)/'report.json', report)
            # Hard links publish without clobbering another invocation's output.
            import os
            published_report = False
            try:
                if report is not None:
                    os.link(Path(folder)/'report.json', report_path)
                    published_report = True
                os.link(temporary, request.output)
            except OSError:
                if published_report:
                    report_path.unlink(missing_ok=True)
                raise
        return request.output

    @staticmethod
    def _validate_segment(segment, duration: float) -> None:
        if not isfinite(segment.duration) or abs(segment.duration - duration) > 1e-8:
            raise PipelineError("Aligned/generated segment has the wrong duration")
        if any(n.start >= duration or n.start + n.duration > duration + 1e-8 for n in segment.notes):
            raise PipelineError("Aligned/generated notes exceed the selected interval")


def prepare(runtime: Runtime, config: TrainingConfig):
    runtime.require("prepare")
    if not config.data_root.is_dir():
        raise PipelineError(f"Dataset directory not found: {config.data_root}")
    if runtime.batch_builder is not None and hasattr(runtime.batch_builder, "configure"):
        runtime.batch_builder.configure(config)
    splits = runtime.data.prepare(config)
    splits.validate()
    return splits


def aggregate(batches: Iterable[Batch], step, *, progress: str | None = None) -> dict[str, float]:
    totals: dict[str, float] = {}
    weight = 0
    expected = None
    started = last_report = monotonic()
    count = 0
    if progress:
        report(f"{progress}: starting")
    for count, batch in enumerate(batches, 1):
        metrics = dict(step(batch))
        if not metrics or any(not isfinite(v) for v in metrics.values()):
            raise PipelineError("A training/evaluation step returned empty or nonfinite metrics")
        if expected is not None and set(metrics) != expected:
            raise PipelineError("Metric names changed within an epoch")
        expected = set(metrics)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value * batch.weight
        weight += batch.weight
        now = monotonic()
        if progress and (count == 1 or count % 50 == 0 or now - last_report >= 10):
            loss = f" loss={totals['loss'] / weight:.6f}" if 'loss' in totals else ''
            report(f"{progress}: batch={count} samples={weight}{loss} elapsed={now-started:.1f}s")
            last_report = now
    if not weight:
        raise PipelineError("Dataset yielded no batches")
    result = {name: value / weight for name, value in totals.items()}
    if progress:
        metrics = ' '.join(f'{name}={value:.6f}' for name, value in result.items())
        report(f"{progress}: complete batches={count} samples={weight} elapsed={monotonic()-started:.1f}s {metrics}")
    return result


class TrainingPipeline:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    def run(self, config: TrainingConfig) -> TrainingState:
        r = self.runtime
        r.require("train")
        policy = config.adapter_options.get('validation')
        if policy is not None:
            if (not isinstance(policy, dict)
                    or set(policy) - {'generation_samples', 'full_generation_every'}
                    or any(type(policy.get(k, default)) is not int or policy.get(k, default) <= 0
                           for k, default in (('generation_samples', 64), ('full_generation_every', 5)))):
                raise PipelineError('validation requires positive generation_samples/full_generation_every')
            if config.selection_metric.startswith('subset_'):
                raise PipelineError('Checkpoint selection cannot use subset generation metrics')
        if config.resume is not None and not config.resume.is_file():
            raise PipelineError(f"Resume checkpoint not found: {config.resume}")
        if config.output_dir.exists() and not config.output_dir.is_dir():
            raise PipelineError("Training output must be a directory")
        if (config.output_dir.exists() and any(p.name != 'data_summary.json' for p in config.output_dir.iterdir())
                and config.resume is None):
            raise PipelineError("Training output is not empty; choose a new directory or resume explicitly")
        report(f"Training: preparing data from {config.data_root}")
        splits = prepare(r, config)
        report(f"Training: initializing {config.spec.architecture}; epochs={config.epochs} "
               f"seed={config.seed} output={config.output_dir}")
        r.trainer.initialize(config, r.model, r.loss_composer)
        report("Training: initialization complete")
        if config.resume is not None:
            report(f"Training: restoring {config.resume}")
        state = (r.checkpoints.restore(config.resume, r.trainer, config)
                 if config.resume is not None else TrainingState())
        if state.epoch < 0 or state.bad_epochs < 0 or state.epoch > config.epochs:
            raise PipelineError("Invalid resumed training state")
        write_json(config.output_dir / "run.json", {"config": asdict(config), "splits": asdict(splits)})
        while state.epoch < config.epochs and state.bad_epochs < config.patience:
            epoch = state.epoch + 1
            started = monotonic()
            label = f"Epoch {epoch}/{config.epochs}"
            train = aggregate(self._batches(config, "train", epoch), r.trainer.train_step,
                              progress=f"{label} train")
            # Fixed validation seed/epoch prevents augmentation or sampling from drifting per epoch.
            validation, scope = self._validation(config, epoch)
            if config.selection_metric not in validation:
                raise PipelineError(f"Missing selection metric: {config.selection_metric}")
            score = validation[config.selection_metric]
            better = state.best is None or (score < state.best if config.minimize else score > state.best)
            row = {"epoch": epoch, "train": train, "validation": validation}
            if policy is not None:
                row['validation_generation'] = scope
            state = replace(state, epoch=epoch, best=score if better else state.best,
                            bad_epochs=0 if better else state.bad_epochs + 1,
                            history=state.history + (row,))
            if better:
                r.checkpoints.save(config.output_dir / "best.pt", r.trainer, config, state)
            r.checkpoints.save(config.output_dir / "last.pt", r.trainer, config, state)
            write_json(config.output_dir / "history.json", list(state.history))
            report(f"{label}: {config.selection_metric}={score:.6f} best={state.best:.6f} "
                   f"patience={state.bad_epochs}/{config.patience} elapsed={monotonic()-started:.1f}s; "
                   f"saved {'best.pt, ' if better else ''}last.pt")
        reason = 'early stopping' if state.bad_epochs >= config.patience else 'epoch limit reached'
        report(f"Training complete: {reason}; epoch={state.epoch}/{config.epochs} output={config.output_dir}")
        return state

    def _validation(self, config, epoch):
        trainer = self.runtime.trainer
        policy = config.adapter_options.get('validation')
        label = f'Epoch {epoch}/{config.epochs} validation'
        if (policy is None or epoch % policy.get('full_generation_every', 5) == 0
                or config.selection_metric.startswith(('generated_', 'chord_on_generated_', 'chord_off_generated_'))
                or not all(hasattr(trainer, name) for name in ('validation_loss_step', 'generation_step'))):
            samples = 0
            def batches():
                nonlocal samples
                for batch in self._batches(config, 'validation', 0):
                    samples += batch.weight
                    yield batch
            metrics = aggregate(batches(), trainer.validation_step,
                                progress=f'{label} (full sequential generation)')
            return metrics, {'scope': 'full', 'samples': samples}

        limit = policy.get('generation_samples', 64)
        candidates = []
        total = 0
        seed = config.adapter_options.get('evaluation_seed', 0)
        def loss_step(batch):
            nonlocal candidates, total
            if not isinstance(batch.payload, tuple) or len(batch.payload) != batch.weight:
                raise PipelineError('Subset generation requires tuple batches with one item per sample')
            total += batch.weight
            # Keep only a bounded, deterministic subset spread across the whole
            # validation split; membership does not depend on batch boundaries.
            for sample in batch.payload:
                identity = sample.sample_id
                rank = sha256(f'{seed}:validation-generation:{identity}'.encode()).digest()
                candidates.append((rank, identity, sample))
            candidates = sorted(candidates, key=lambda item: item[:2])[:limit]
            return trainer.validation_loss_step(batch)
        metrics = aggregate(self._batches(config, 'validation', 0), loss_step,
                            progress=f'{label} loss (all samples)')
        size = config.adapter_options.get('batch_size', 8)
        def subset_batches():
            for start in range(0, len(candidates), size):
                payload = tuple(item[2] for item in candidates[start:start+size])
                yield Batch(payload, len(payload))
        report(f'{label}: sequential generation on fixed subset {len(candidates)}/{total} samples')
        generated = aggregate(subset_batches(), trainer.generation_step,
                              progress=f'{label} fixed-subset generation')
        metrics.update({f'subset_{name}': value for name, value in generated.items()})
        return metrics, {'scope': 'subset', 'samples': len(candidates), 'total_samples': total,
                         'sample_ids': [item[1] for item in candidates]}


    def _batches(self, config: TrainingConfig, split: str, epoch: int):
        for index, batch in enumerate(self.runtime.data.batches(split, epoch, config.seed)):
            prepared = self.runtime.batch_builder.build(
                batch, split=split, epoch=epoch, seed=config.seed,
                batch_index=index, spec=config.spec)
            if prepared.weight != batch.weight:
                raise PipelineError("Batch builder changed metric weight")
            yield prepared


def evaluate(runtime: Runtime, config: TrainingConfig, checkpoint: Path, split: str) -> Mapping[str, float]:
    runtime.require("evaluate")
    if split not in ("validation", "test"):
        raise PipelineError("Evaluation split must be validation or test")
    if not checkpoint.is_file():
        raise PipelineError(f"Checkpoint not found: {checkpoint}")
    prepare(runtime, config)
    metrics = dict(runtime.evaluator.evaluate(runtime.data, runtime.batch_builder, runtime.model,
                                              checkpoint, split, config.seed, config.spec))
    if not metrics or any(not isfinite(v) for v in metrics.values()):
        raise PipelineError("Evaluator returned empty or nonfinite metrics")
    return metrics
