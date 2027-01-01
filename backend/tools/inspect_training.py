"""Overfit fixed real POP909 windows; export local B only, never claim full-song merge."""
import argparse
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from hum2edit.adapters.engine import generated_metrics
from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.tensors import teacher_prefix, tensorize
from hum2edit.adapters.tokenizer import GridTokenizer
from hum2edit.cli import load_config
from hum2edit.domain import Batch, Encoded, MidiDocument, TrainingState
from hum2edit.models.rollout import rollout
from hum2edit.workflows import prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/smoke_pr.json'))
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--windows', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('artifacts/training_pr'))
    args = parser.parse_args()
    if args.steps <= 0 or not 1 <= args.windows <= 4:
        parser.error('steps must be positive; windows must be 1..4')
    _, base = load_config(args.config)
    options = json.loads(json.dumps(base.adapter_options, default=str))
    options['optimization'].update(total_steps=args.steps, hum_dropout=0.)
    config = replace(base, output_dir=args.output/'prepare', adapter_options=options)
    runtime = build_runtime()
    prepare(runtime, config)
    raw_samples = tuple(islice(runtime.data.examples('train', 1, config.seed), args.windows))
    raw = Batch(raw_samples, len(raw_samples))
    encoded = runtime.batch_builder.build(raw, split='train', epoch=1, seed=config.seed, batch_index=0, spec=config.spec)
    engine = runtime.trainer
    engine.initialize(config, runtime.model, runtime.loss_composer)
    data = tensorize(encoded, runtime.model.device)

    @torch.no_grad()
    def probe():
        runtime.model.network.eval()
        # Cover all next-frame positions, instead of reporting one lucky sampled k.
        sums = []
        length = int(data.condition.target_mask.sum(1).max())
        for k in range(length):
            counts = [min(k, int(row.sum()) - 1) for row in data.condition.target_mask]
            sums.append(float(engine._loss(teacher_prefix(data, counts), include_style=False)['total']))
        generated = rollout(runtime.model.network, data.condition, options=runtime.model.generation)
        target = data.condition.target_mask
        return {'mean_teacher_prefix_loss': float(np.mean(sums)),
                'generated_grid_exact_match': bool(torch.equal(generated.music[target], data.labels[target])),
                **generated_metrics(data.condition, generated, data.labels)}, generated

    before, _ = probe()
    started = time.monotonic()
    history = []
    for index in range(args.steps):
        result = engine.train_step(encoded)
        if index == 0 or (index+1) % 100 == 0 or index+1 == args.steps:
            history.append({'step': index+1, **result})
    elapsed = time.monotonic() - started
    after, generated = probe()
    checkpoint = args.output/'overfit.pt'
    runtime.checkpoints.save(checkpoint, engine, config, TrainingState())
    loaded = runtime.model.generate(encoded.payload[0].condition, checkpoint, 0)
    np.testing.assert_array_equal(loaded.values.music, generated.music[0].cpu().numpy())
    codec = GridTokenizer()
    for b, sample in enumerate(encoded.payload):
        values = sample.condition.values
        duration = (values.layout.gap_end-values.layout.gap_start)/4
        target_music = values.music.copy()
        target_music[values.target_mask] = sample.labels[values.target_mask]
        predictions = generated.music[b].cpu().numpy()
        for name, music in (('reference', target_music), ('generated', predictions)):
            condition = Encoded(replace(values, music=music), values.valid_mask, config.spec)
            segment = codec.decode(condition, duration)
            runtime.midi.write(MidiDocument(segment.notes, (0., duration), track_roles=segment.track_roles),
                               args.output/f'{b}_{name}_B.mid')
    report = {'spec': asdict(config.spec), 'model_parameters': sum(p.numel() for p in runtime.model.network.parameters()),
              'device': str(runtime.model.device), 'steps': args.steps, 'elapsed_seconds': elapsed,
              'samples': [s.sample_id for s in encoded.payload], 'before': before, 'after': after,
              'checkpoint_reload_exact': True, 'history': history,
              'state_balance': engine.balance,
              'configuration': asdict(config),
              'scope': 'Fixed TRAIN-window overfit only; reference is tokenizer-decoded labels, not raw MIDI. '
                       'Exact-grid macro note F1 ignores velocity/role; grid_exact_match includes all fields. '
                       'Augmentation/noise settings follow the supplied smoke config. Exported local B is not '
                       'an event-preserving full-song merge, held-out score, or user-audio evaluation.'}
    write_json(args.output/'report.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('configuration', 'history')}, indent=2))


if __name__ == '__main__':
    main()
