"""Left-to-right infilling. Inputs contain no clean labels; A/C are never rewritten."""
from dataclasses import dataclass, replace
import math

import torch

from hum2edit.domain import PipelineError
from hum2edit.adapters.tokenizer import (HOLD, REST, NO_VEL, OFF, ONSET, SUSTAIN,
                                        PR_SPEC, PR_MASK, ROLL_MASK, ROLES, _left_for)

POLICY_VERSION = 'left-to-right-legal-v1'


@dataclass(frozen=True)
class GenerationConfig:
    method: str = 'argmax'
    temperature: float = 0.8

    def __post_init__(self):
        if self.method not in ('argmax', 'sampling'):
            raise PipelineError('generation.method must be argmax or sampling')
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise PipelineError('temperature must be finite and positive')


def _choose(logits, options, generator):
    if options.method == 'argmax':
        return logits.argmax(-1)
    shape = logits.shape[:-1]
    probs = (logits.float() / options.temperature).softmax(-1)
    return torch.multinomial(probs.reshape(-1, logits.shape[-1]).cpu(), 1,
                             generator=generator).reshape(shape).to(logits.device)


@torch.no_grad()
def rollout(network, condition, *, seed=0, options=GenerationConfig(), hum_on=None, chord_on=None):
    if type(seed) is not int or seed < 0:
        raise PipelineError('Generation seed must be a nonnegative integer')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    target = condition.target_mask
    if (target & ~condition.valid_mask).any() or not target.any(1).all():
        raise PipelineError('Invalid rollout target')
    if len(condition.layouts) != len(target):
        raise PipelineError('Rollout needs one visible boundary layout per sample')
    music = condition.music.clone()
    n = len(music)
    is_pr = condition.spec == PR_SPEC
    mask_ids = torch.as_tensor(PR_MASK if is_pr else ROLL_MASK, device=music.device)
    if not torch.all(music[target] == mask_ids):
        raise PipelineError('Free-running generation must start from all-MASK B, without target answers')
    for row in target:
        positions = row.nonzero().flatten()
        if positions[-1] - positions[0] + 1 != len(positions):
            raise PipelineError('Rollout target must be contiguous')
    if is_pr:
        active = torch.tensor([[_left_for(layout, role) is not None for role in ('MELODY', 'BASS')]
                               for layout in condition.layouts], dtype=torch.bool, device=music.device)
    else:
        active = torch.zeros(n, 3, 128, dtype=torch.bool, device=music.device)
        for b, layout in enumerate(condition.layouts):
            for r, role in enumerate(ROLES):
                for pitch in range(128):
                    active[b, r, pitch] = _left_for(layout, role, pitch) is not None
    order = target.long().cumsum(1) - 1
    mode = network.training
    network.eval()
    try:
        for j in range(int(target.sum(1).max())):
            select = target & (order == j)
            b, t = select.nonzero(as_tuple=True)
            flags = {} if chord_on is None else {"chord_on": chord_on}
            prediction = network(replace(condition, music=music), select=select, hum_on=hum_on, **flags)
            if is_pr:
                fields = []
                for k, key in enumerate(('melody', 'bass')):
                    logits = prediction[key].clone()
                    logits[~active[b, k], HOLD] = -torch.inf
                    fields.append(_choose(logits, options, generator))
                fields.append(_choose(prediction['harmony'], options, generator))
                onset = (fields[0] < HOLD) | (fields[1] < HOLD) | (fields[2] != 0)
                velocity = torch.full_like(fields[0], NO_VEL)
                if onset.any():
                    velocity[onset] = _choose(prediction['velocity'][onset, :NO_VEL], options, generator)
                music[b, t] = torch.stack([*fields, velocity], -1)
                for k in range(2):
                    active[b, k] = fields[k] != REST
            else:
                logits = prediction['state'].clone()
                logits[..., SUSTAIN].masked_fill_(~active[b], -torch.inf)
                states = _choose(logits, options, generator)
                onsets = states == ONSET
                velocity = torch.full_like(states, NO_VEL)
                if onsets.any():
                    velocity[onsets] = _choose(prediction['velocity'][onsets], options, generator)
                music[b, t] = torch.stack([states, velocity], -1)
                active[b] = states != OFF
    finally:
        network.train(mode)
    return replace(condition, music=music)
