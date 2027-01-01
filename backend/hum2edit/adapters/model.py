"""Runtime model port. Checkpoints configure the same network used in training."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hum2edit.domain import Encoded, PipelineError
from hum2edit.models.bidirectional import BidirectionalNetwork, NetworkConfig
from hum2edit.models.rollout import GenerationConfig, rollout
from .tensors import TensorCondition, tensorize
from .tokenizer import GridInputs


class TorchInfillingModel:
    def __init__(self):
        self.network = None
        self.generation = GenerationConfig()

    def configure(self, spec, options=None, device='cpu', generation=None):
        config = NetworkConfig(**(options or {}))
        self.network = BidirectionalNetwork(spec, config).to(device)
        self.generation = GenerationConfig(**(generation or {}))

    @property
    def device(self):
        if self.network is None:
            raise PipelineError('Numerical model is not initialized')
        return next(self.network.parameters()).device

    def forward(self, batch):
        data = tensorize(batch, self.device)
        return self.network(data.condition, select=data.select, hum_on=data.hum_on, chord_on=data.chord_on)

    def load(self, path: Path, expected_spec, device='cpu'):
        from .checkpoints import read_checkpoint, validate_inference
        checkpoint = read_checkpoint(path)
        validate_inference(checkpoint, expected_spec)
        threads = checkpoint['metadata']['options'].get('optimization', {}).get('threads', 1)
        if type(threads) is not int or threads <= 0:
            raise PipelineError('Invalid checkpoint inference thread count')
        torch.set_num_threads(threads)
        config = NetworkConfig(**checkpoint['network_config'])
        # Preserve Parameter identities when the shared training/inference model
        # already has the right architecture; optimizers may hold these objects.
        if (self.network is None or self.network.spec != expected_spec
                or self.network.config != config or self.device != torch.device(device)):
            self.configure(expected_spec, checkpoint['network_config'], device, checkpoint['generation'])
        else:
            self.generation = GenerationConfig(**checkpoint['generation'])
        try:
            self.network.load_state_dict(checkpoint['model'], strict=True)
        except RuntimeError as exc:
            raise PipelineError(f'Incompatible model weights: {exc}') from exc
        self.network.eval()
        return checkpoint

    def inference_settings(self, path, expected_spec):
        from .checkpoints import read_checkpoint, validate_inference
        saved = read_checkpoint(path)
        validate_inference(saved, expected_spec)
        return {'window_bars': saved['metadata']['options'].get('window_bars', 16),
                'max_steps': saved['network_config']['max_len']}

    def generate(self, condition: Encoded, checkpoint: Path, seed: int) -> Encoded:
        if not isinstance(condition.values, GridInputs):
            raise PipelineError('Generation expects unbatched GridInputs')
        self.load(checkpoint, condition.spec, 'cpu' if self.network is None else self.device)
        values = condition.values
        if not np.array_equal(condition.valid_mask, values.valid_mask):
            raise PipelineError('Encoded validity masks differ')
        def tensor(value, dtype):
            return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=self.device).unsqueeze(0)
        data = TensorCondition(tensor(values.music, torch.long), tensor(values.humming, torch.float32),
                               tensor(values.valid_mask, torch.bool), tensor(values.target_mask, torch.bool),
                               condition.spec, (values.layout,),
                               None if values.chords is None else tensor(values.chords, torch.float32),
                               None if values.chord_available is None else tensor(values.chord_available, torch.bool))
        generated = rollout(self.network, data, seed=seed, options=self.generation)
        music = generated.music[0].cpu().numpy().copy()
        return Encoded(replace(values, music=music), values.valid_mask.copy(), condition.spec)
