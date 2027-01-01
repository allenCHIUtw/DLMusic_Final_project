"""Small real-POP909 integration/overhead probe; never writes model checkpoints."""
import argparse
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.tensors import tensorize
from hum2edit.cli import load_config
from hum2edit.domain import Batch
from hum2edit.workflows import prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/style_loss_review'))
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1:
        parser.error('batch-size and repeats must be positive')
    report = {'torch': torch.__version__, 'device': args.device,
              'hardware': torch.cuda.get_device_name() if args.device == 'cuda' else 'CPU',
              'scope': 'One fixed real TRAIN batch, untrained production-sized networks; '
                       '2 warmup + measured updates per arm. Not a quality experiment; '
                       'shared-GPU timings are illustrative, not an isolated benchmark.', 'results': {}}
    for kind, filename in (('pr', 'pipeline.json'), ('roll', 'pipeline_roll.json')):
        _, base = load_config(Path('configs')/filename)
        options = dict(base.adapter_options)
        options.update(batch_size=args.batch_size, song_cache_size=4)
        options['optimization'] = {**options['optimization'], 'device': args.device,
                                   'state_class_weights': [1., 1., 1.], 'total_steps': 500}
        config = replace(base, output_dir=args.output/kind, adapter_options=options)
        runtime = build_runtime()
        prepare(runtime, config)
        samples = tuple(islice(runtime.data.examples('train', 1, config.seed), args.batch_size))
        encoded = runtime.batch_builder.build(Batch(samples, len(samples)), split='train', epoch=1,
                                             seed=config.seed, batch_index=0, spec=config.spec)
        arms = {}
        for name, weight in (('ce', 0.), ('ce_style', .5)):
            options = {**config.adapter_options, 'optimization': {
                **config.adapter_options['optimization'], 'style_weight': weight}}
            configured = replace(config, adapter_options=options)
            runtime.trainer.initialize(configured, runtime.model, runtime.loss_composer)
            runtime.trainer.step = 200  # Fully enabled style, not zero-weight warmup.
            data = tensorize(encoded, runtime.model.device)
            batch = Batch(data, len(samples))
            def sync():
                if args.device == 'cuda':
                    torch.cuda.synchronize()
            for _ in range(2):
                runtime.trainer.train_step(batch)
            sync()
            if args.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            durations = []
            for _ in range(args.repeats):
                sync()
                start = time.perf_counter()
                metrics = runtime.trainer.train_step(batch)
                sync()
                durations.append(1000*(time.perf_counter()-start))
            peak = torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else None
            validation = runtime.trainer.validation_loss_step(batch)
            arms[name] = {'step_ms': durations, 'median_step_ms': statistics.median(durations),
                          'peak_allocated_mib': peak,
                          'train': metrics, 'validation': validation}
        report['results'][kind] = {'batch_size': len(samples), 'sequence_length': data.select.shape[1],
            'gap_lengths': data.select.sum(1).tolist(), 'sample_ids': list(data.sample_ids),
            'network': options['network'], 'state_class_weights': [1., 1., 1.],
            'arms': arms, 'median_time_ratio': arms['ce_style']['median_step_ms']/arms['ce']['median_step_ms']}
        del data, batch, runtime
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    write_json(args.output/'probe.json', report)
    print(json.dumps({k: {'median_time_ratio': v['median_time_ratio'],
                         'ce_ms': v['arms']['ce']['median_step_ms'],
                         'style_ms': v['arms']['ce_style']['median_step_ms']}
                      for k, v in report['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
