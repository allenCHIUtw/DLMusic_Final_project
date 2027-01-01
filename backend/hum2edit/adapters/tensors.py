"""Explicit torch conditions, separate labels, and teacher-forced prefix preparation."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from hum2edit.domain import Batch, ModelSpec, PipelineError
from .tokenizer import (GridBatchInputs, PR_SPEC, ROLL_SPEC, TrainingTensorBatch,
                        collate_training)


@dataclass(frozen=True)
class TensorCondition:
    music: torch.Tensor
    humming: torch.Tensor
    valid_mask: torch.Tensor
    target_mask: torch.Tensor
    spec: ModelSpec
    layouts: tuple
    chords: torch.Tensor | None = None
    chord_available: torch.Tensor | None = None


@dataclass(frozen=True)
class TensorBatch:
    condition: TensorCondition
    labels: torch.Tensor
    supervision_mask: torch.Tensor
    sample_ids: tuple[str, ...]
    select: torch.Tensor
    prefix_mask: torch.Tensor
    hum_on: torch.Tensor | None = None
    chord_on: torch.Tensor | None = None


def tensorize(batch: Batch, device='cpu') -> TensorBatch:
    payload = batch.payload
    if isinstance(payload, TensorBatch):
        return payload
    if isinstance(payload, tuple):
        payload = collate_training(payload)
    if not isinstance(payload, TrainingTensorBatch):
        raise PipelineError('Expected tokenized TrainingTokens or TrainingTensorBatch')
    values = payload.condition.values
    if not isinstance(values, GridBatchInputs):
        raise PipelineError('Expected GridBatchInputs')
    if batch.weight != len(payload.sample_ids):
        raise PipelineError('Numerical batch weight must equal its sample count')
    def tensor(value, dtype):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=device)
    valid = tensor(values.valid_mask, torch.bool)
    target = tensor(values.target_mask, torch.bool)
    condition = TensorCondition(tensor(values.music, torch.long), tensor(values.humming, torch.float32),
                                valid, target, payload.condition.spec, values.layouts,
                                None if values.chords is None else tensor(values.chords, torch.float32),
                                None if values.chord_available is None else tensor(values.chord_available, torch.bool))
    if (target & ~valid).any() or not target.any(1).all():
        raise PipelineError('Every sample needs a nonempty valid target')
    # A single contiguous gap is required by both prefix training and rollout.
    for row in target:
        positions = row.nonzero().flatten()
        if positions[-1] - positions[0] + 1 != len(positions):
            raise PipelineError('Target must be contiguous')
    return TensorBatch(condition, tensor(payload.labels, torch.long),
                       tensor(payload.supervision_mask, torch.bool), payload.sample_ids,
                       target.clone(), torch.zeros_like(target))


def require_pop_supervision(batch: TensorBatch):
    """Fail closed on melody-only / evaluation-only HumTrans tensor batches."""
    target = batch.condition.target_mask
    if batch.condition.spec == PR_SPEC:
        valid = batch.supervision_mask[target].all()
    elif batch.condition.spec == ROLL_SPEC:
        valid = batch.supervision_mask[..., 0][target].all()
    else:
        raise PipelineError('Unsupported training representation')
    if not valid:
        raise PipelineError('POP909 full supervision required; HumTrans is evaluation-only')


def teacher_prefix(batch: TensorBatch, counts) -> TensorBatch:
    """Reveal exactly k clean frames; never reveal the selected frame or its suffix.

    target_mask remains the complete original gap for humming memory positions.
    This is the only training operation allowed to copy labels into music inputs.
    """
    require_pop_supervision(batch)
    target = batch.condition.target_mask
    counts = torch.as_tensor(counts, dtype=torch.long, device=target.device)
    if counts.shape != (len(target),) or (counts < 0).any() or (counts >= target.sum(1)).any():
        raise PipelineError('Prefix k must satisfy 0 <= k < gap length for each sample')
    order = target.long().cumsum(1) - 1
    prefix = target & (order < counts[:, None])
    select = target & (order == counts[:, None])
    music = batch.condition.music.clone()
    music[prefix] = batch.labels[prefix]
    return replace(batch, condition=replace(batch.condition, music=music), select=select, prefix_mask=prefix)
