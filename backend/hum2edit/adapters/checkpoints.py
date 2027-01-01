"""Atomic, versioned, trusted-local torch checkpoints with full epoch-boundary resume."""
from dataclasses import asdict
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from hum2edit.domain import ModelSpec, PipelineError, TrainingState
from hum2edit.models.bidirectional import NetworkConfig
from hum2edit.models.rollout import GenerationConfig, POLICY_VERSION
from .engine import TRAINING_POLICY, LEGACY_TRAINING_POLICY, _json_value
from .tokenizer import vocabulary

FORMAT = 'hum2edit-torch-full-mask-v1'
LEGACY_FORMAT = 'hum2edit-torch-prefix-v1'


def read_checkpoint(path):
    try:
        # This application only accepts trusted local checkpoints, not uploaded pickle files.
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=False)
    except (RuntimeError, ValueError, EOFError) as exc:
        raise PipelineError(f'Cannot read checkpoint: {exc}') from exc
    if not isinstance(checkpoint, dict) or checkpoint.get('format') not in (FORMAT, LEGACY_FORMAT):
        raise PipelineError('Incompatible checkpoint format; legacy PR weights require explicit conversion')
    required = {'spec', 'network_config', 'generation', 'vocabulary', 'training_policy',
                'rollout_policy', 'model', 'metadata'}
    if required - checkpoint.keys():
        raise PipelineError('Checkpoint lacks required architecture/policy metadata')
    return checkpoint


def validate_inference(checkpoint, expected_spec):
    try:
        spec = ModelSpec(**checkpoint['spec'])
        NetworkConfig(**checkpoint['network_config'])
        GenerationConfig(**checkpoint['generation'])
    except (TypeError, ValueError) as exc:
        raise PipelineError(f'Invalid checkpoint model configuration: {exc}') from exc
    if spec != expected_spec or checkpoint['vocabulary'] != _json_value(vocabulary(expected_spec)):
        raise PipelineError('Checkpoint ModelSpec/vocabulary mismatch')
    policy = checkpoint['training_policy']
    format_policy = {FORMAT: TRAINING_POLICY, LEGACY_FORMAT: LEGACY_TRAINING_POLICY}
    if (format_policy.get(checkpoint['format']) != policy or checkpoint['rollout_policy'] != POLICY_VERSION):
        raise PipelineError('Checkpoint training/rollout policy mismatch')
    metadata = checkpoint['metadata']
    expected = {'spec': checkpoint['spec'], 'vocabulary': checkpoint['vocabulary'],
                'network': checkpoint['network_config'], 'generation': checkpoint['generation'],
                'training_policy': policy, 'rollout_policy': POLICY_VERSION}
    if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
        raise PipelineError('Checkpoint internal metadata is inconsistent')
    if {'dataset', 'effective_humming', 'state_balance', 'options', 'total_steps'} - metadata.keys():
        raise PipelineError('Checkpoint lacks preprocessing or state-balance provenance')
    if policy == TRAINING_POLICY and 'effective_augmentation' not in metadata:
        raise PipelineError('Checkpoint lacks augmentation policy provenance')


class TorchCheckpoints:
    def save(self, path, engine, config, state):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {'format': FORMAT, 'spec': asdict(config.spec),
                      'network_config': asdict(engine.model.network.config),
                      'generation': asdict(engine.model.generation),
                      'vocabulary': _json_value(vocabulary(config.spec)),
                      'training_policy': TRAINING_POLICY, 'rollout_policy': POLICY_VERSION,
                      'metadata': engine.metadata, 'model': engine.model.network.state_dict(),
                      'optimizer': engine.optimizer.state_dict(), 'scheduler': engine.scheduler.state_dict(),
                      'step': engine.step, 'training_state': asdict(state),
                      'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                              'torch': torch.get_rng_state(),
                              'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                              'prefix': engine.prefix_rng.get_state(), 'condition': engine.condition_rng.get_state()}}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.checkpoint-', delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(checkpoint, handle)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def restore(self, path, engine, config):
        checkpoint = read_checkpoint(path)
        validate_inference(checkpoint, config.spec)
        if checkpoint['training_policy'] != TRAINING_POLICY:
            raise PipelineError('Resume training policy mismatch: old prefix checkpoints are inference-only; '
                                'start a new full-mask training run')
        metadata = dict(checkpoint['metadata'])
        metadata['network'] = asdict(NetworkConfig(**metadata['network']))
        if metadata != engine.metadata:
            raise PipelineError('Resume metadata mismatch: network, preprocessing, splits, seed or schedule changed')
        required = {'optimizer', 'scheduler', 'step', 'training_state', 'rng'}
        if required - checkpoint.keys():
            raise PipelineError('Checkpoint is missing full resume state')
        if type(checkpoint['step']) is not int or not 0 <= checkpoint['step'] <= engine.total_steps:
            raise PipelineError('Invalid checkpoint optimizer step')
        try:
            raw = checkpoint['training_state']
            state = TrainingState(**{**raw, 'history': tuple(raw['history'])})
            rng = checkpoint['rng']
            if {'python', 'numpy', 'torch', 'cuda', 'prefix', 'condition'} - rng.keys():
                raise PipelineError('Checkpoint is missing RNG state')
            if state.epoch < 0 or state.epoch > config.epochs or state.bad_epochs < 0:
                raise PipelineError('Invalid checkpoint training state')
            if rng['cuda'] and (not torch.cuda.is_available() or len(rng['cuda']) != torch.cuda.device_count()):
                raise PipelineError('CUDA RNG environment differs; exact resume cannot be guaranteed')
            engine.model.network.load_state_dict(checkpoint['model'], strict=True)
            engine.optimizer.load_state_dict(checkpoint['optimizer'])
            engine.scheduler.load_state_dict(checkpoint['scheduler'])
            engine.step = checkpoint['step']
            engine.prefix_rng.set_state(rng['prefix'])
            engine.condition_rng.set_state(rng['condition'])
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'])
            if rng['cuda']:
                torch.cuda.set_rng_state_all(rng['cuda'])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f'Invalid checkpoint resume state: {exc}') from exc
        return state
