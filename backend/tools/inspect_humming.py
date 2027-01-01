"""Verify shared humming on real POP909 batches, without a model or target prediction."""
import argparse
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
import runpy
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hum2edit.adapters.humming_core import simulate_hum
from hum2edit.adapters.factory import build_runtime
from hum2edit.adapters.humming import DEFAULT_THETA
from hum2edit.adapters.tokenizer import PR_SPEC, ROLL_SPEC, collate_training
from hum2edit.cli import load_config
from hum2edit.workflows import prepare, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/pipeline.json'))
    parser.add_argument('--batches', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('artifacts/humming/checks.json'))
    parser.add_argument('--pr-reference', type=Path, help='Optional original PR hum_degrade_v3.py')
    args = parser.parse_args()
    if args.batches < 1:
        parser.error('--batches must be positive')
    _, config = load_config(args.config)
    runtime = build_runtime(); prepare(runtime, config)
    checks = {}
    for split in ('train', 'validation', 'test'):
        samples = voiced = empty = 0
        for index, batch in enumerate(islice(runtime.data.batches(split, 1, config.seed), args.batches)):
            def build(spec, raw=batch, epoch=1, seed=config.seed, batch_index=index):
                return runtime.batch_builder.build(raw, split=split, epoch=epoch, seed=seed,
                                                   batch_index=batch_index, spec=spec).payload
            pr = build(PR_SPEC); roll = build(ROLL_SPEC)
            collate_training(pr); collate_training(roll)
            for a, b in zip(pr, roll):
                np.testing.assert_array_equal(a.condition.values.humming, b.condition.values.humming)
                assert a.humming_metadata == b.humming_metadata
                values = a.condition.values
                assert np.isfinite(values.humming).all()
                assert not values.humming[~values.target_mask].any()
                count = int(values.humming[:, 1].sum()); voiced += count; empty += count == 0
                samples += 1
            if split != 'train':
                other = build(PR_SPEC, epoch=99, seed=9999, batch_index=9999)
                for a, b in zip(pr, other):
                    np.testing.assert_array_equal(a.condition.values.humming, b.condition.values.humming)
                    np.testing.assert_array_equal(a.condition.values.music, b.condition.values.music)
            # Changing labels with a fixed humming trace cannot affect model inputs.
            for original in batch.payload:
                trace = runtime.humming_condition_builder.build(
                    runtime.melody_extractor.extract(original.target), split=split, seed=123)
                altered = replace(original, target=replace(original.target, notes=(), ties_in=(), ties_out=()))
                for spec in (PR_SPEC, ROLL_SPEC):
                    a = runtime.tokenizer.encode_training(original, trace, spec).condition.values
                    b = runtime.tokenizer.encode_training(altered, trace, spec).condition.values
                    np.testing.assert_array_equal(a.music, b.music)
                    np.testing.assert_array_equal(a.humming, b.humming)
        checks[split] = dict(samples=samples, voiced_steps=voiced, empty_humming_samples=empty,
                             same_humming_between_codecs=True, finite_features=True,
                             fixed_condition_label_isolation=True)
    parity = None
    if args.pr_reference:
        reference = runpy.run_path(str(args.pr_reference))
        tokens = np.array([128, 128, 129, 60, 128, 128, 62, 128, 64, 128, 129, 67, 128] * 3)
        for seed in range(100):
            sigma = (seed % 9) / 4
            a = reference['simulate_hum'](tokens, DEFAULT_THETA, sigma, np.random.default_rng(seed), 57)
            b = simulate_hum(tokens, DEFAULT_THETA, sigma, np.random.default_rng(seed), 57)
            np.testing.assert_allclose(a[0], b[0], rtol=0, atol=0, equal_nan=True)
            np.testing.assert_array_equal(a[1], b[1])
        parity = dict(fixtures=100, sigma_range=[0, 2], exact_pitch_and_onset=True,
                      reference_commit='20cac7311fbb3d6362c22ff82b494245bc86b71c')
    report = dict(model_executed=False, checks=checks, pr_numerical_parity=parity)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
