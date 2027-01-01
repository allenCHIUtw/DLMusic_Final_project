"""CLI for the shared application workflows; dry-run needs no ML dependencies."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .domain import BarRange, InferenceRequest, ModelSpec, PipelineError, TrainingConfig
from .runtime import Runtime, build_runtime
from .workflows import InferencePipeline, TrainingPipeline, evaluate, prepare, write_json


def load_config(path: Path) -> tuple[ModelSpec, TrainingConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {"model", "training"}:
        raise ValueError("Config must contain only model/training sections")
    spec = ModelSpec(**raw.get("model", {}))
    training = dict(raw.get("training", {}))
    for key in ("data_root", "output_dir", "resume"):
        if key in training and training[key] is not None:
            value = Path(training[key]).expanduser()
            training[key] = value if value.is_absolute() else (path.resolve().parent / value).resolve()
    options = dict(training.get("adapter_options", {}))
    for key in ("manifest_path", "split_manifest"):
        if key in options:
            value = Path(options[key]).expanduser()
            options[key] = value if value.is_absolute() else (path.resolve().parent / value).resolve()
    humming = dict(options.get("humming", {}))
    if humming.get("fit_path") is not None:
        value = Path(humming["fit_path"]).expanduser()
        humming["fit_path"] = value if value.is_absolute() else (path.resolve().parent / value).resolve()
    if humming:
        options["humming"] = humming
    if options:
        training["adapter_options"] = options
    return spec, TrainingConfig(spec=spec, **training)


def inspect_batches(runtime, config, split, epoch, count):
    """Exercise real data -> augmentation -> simulation -> codec -> collation, no model."""
    from itertools import islice
    import numpy as np
    from .adapters.tokenizer import collate_training
    if count < 1 or epoch < 0:
        raise PipelineError("batches must be positive and epoch nonnegative")
    runtime.require("inspect-batch")
    prepare(runtime, config)
    reports = []
    for index, raw in enumerate(islice(runtime.data.batches(split, epoch, config.seed), count)):
        batch = runtime.batch_builder.build(raw, split=split, epoch=epoch, seed=config.seed,
                                            batch_index=index, spec=config.spec)
        tensors = collate_training(batch.payload)
        inputs = tensors.condition.values
        if not np.isfinite(inputs.humming).all():
            raise PipelineError("Nonfinite humming model features")
        reports.append({"music_shape": list(inputs.music.shape), "humming_shape": list(inputs.humming.shape),
                        "supervised_values": int(tensors.supervision_mask.sum()),
                        "voiced_steps": int(inputs.humming[..., 1].sum()),
                        "empty_humming_samples": int((inputs.humming[..., 1].sum(axis=1) == 0).sum()),
                        "samples": [{"sample_id": sample.sample_id, **sample.humming_metadata}
                                    for sample in batch.payload]})
    if not reports:
        raise PipelineError("Dataset yielded no batches")
    noise = runtime.humming_condition_builder
    policy = ({"enabled": noise.enabled, "theta": dict(noise.theta), "parameter_source": noise.parameter_source,
               "parameter_sha256": noise.parameter_sha256, "train_sigma": noise.train_sigma,
               "evaluation_sigma": noise.evaluation_sigma}
              if hasattr(noise, "theta") else {})
    return {"workflow": "inspect-batch", "model_executed": False, "split": split, "epoch": epoch,
            "spec": asdict(config.spec), "humming_policy": policy, "batches": reports}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hum2Edit modular training and inference workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    default_config = Path(__file__).resolve().parents[1] / "configs" / "pipeline.json"
    for name in ("prepare", "train", "evaluate", "infer", "inspect-batch"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=default_config)
        sub.add_argument("--factory", help="Trusted local module:function returning Runtime")
        sub.add_argument("--dry-run", action="store_true", help="Print plan without calling/importing adapters")
        if name in ("infer", "evaluate"):
            sub.add_argument("--checkpoint", type=Path, required=True)
        if name in ("prepare", "evaluate", "inspect-batch"):
            sub.add_argument("--output", type=Path, help="Optional JSON report; otherwise print to stdout")
        if name == "inspect-batch":
            sub.add_argument("--split", choices=("train", "validation", "test"), default="validation")
            sub.add_argument("--epoch", type=int, default=0)
            sub.add_argument("--batches", type=int, default=1)
        if name == "evaluate":
            sub.add_argument("--split", choices=("validation", "test"), default="validation")
        if name == "infer":
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--humming", type=Path, required=True)
            sub.add_argument("--humming-kind", choices=("midi", "audio"), default="midi")
            sub.add_argument("--start-bar", type=int, required=True)
            sub.add_argument("--end-bar", type=int, required=True)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        spec, config = load_config(args.config)
        request = None
        if args.command == "infer":
            request = InferenceRequest(args.source, args.humming, args.output,
                                       BarRange(args.start_bar, args.end_bar), args.checkpoint,
                                       args.humming_kind, args.seed, spec,
                                       inference_options=config.adapter_options.get('inference', {}))
        if args.dry_run:
            result = {"workflow": args.command, "executed": False, "factory": args.factory,
                      "config": asdict(config), "request": asdict(request) if request else None,
                      "required_modules": Runtime().missing(args.command, audio=getattr(args, "humming_kind", "midi") == "audio")}
        else:
            runtime = build_runtime(args.factory)
            if args.command == "inspect-batch":
                result = inspect_batches(runtime, config, args.split, args.epoch, args.batches)
            elif args.command == "prepare":
                result = asdict(prepare(runtime, config))
            elif args.command == "train":
                result = asdict(TrainingPipeline(runtime).run(config))
            elif args.command == "evaluate":
                result = dict(evaluate(runtime, config, args.checkpoint, args.split))
            else:
                result = {"output": str(InferencePipeline(runtime).run(request))}
                report = request.output.with_suffix(request.output.suffix+'.report.json')
                if report.is_file():
                    result['report'] = str(report)
            if args.command in ("prepare", "evaluate", "inspect-batch") and args.output:
                write_json(args.output, result)
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return 0
    except (PipelineError, ValueError, TypeError, OSError, ImportError, AttributeError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

