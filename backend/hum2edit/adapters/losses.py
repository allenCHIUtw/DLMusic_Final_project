"""Per-window POP909 CE with optional PR-derived expected style loss."""
import math

import torch
from torch.nn import functional as F

from hum2edit.domain import PipelineError
from .tensors import TensorBatch, require_pop_supervision
from .tokenizer import PR_SPEC


def _per_sample_ce(logits, labels, eligible, owners, size, class_weights=None):
    """Select valid labels BEFORE CE: PAD/NO_VEL never reach an invalid class."""
    shape = labels.shape
    owner = owners.reshape((-1,) + (1,) * (len(shape) - 1)).expand(shape)
    zero = logits.sum() * 0
    sums = torch.zeros(size, device=logits.device) + zero
    counts = torch.zeros(size, device=logits.device)
    if eligible.any():
        weights = (torch.as_tensor(class_weights, dtype=torch.float32, device=logits.device)
                   if class_weights is not None else None)
        values = F.cross_entropy(logits[eligible].float(), labels[eligible], weight=weights, reduction='none')
        sums = sums.scatter_add(0, owner[eligible], values)
        normalizer = torch.ones_like(values) if weights is None else weights[labels[eligible]]
        counts = counts.scatter_add(0, owner[eligible], normalizer)
    return sums / counts.clamp_min(1), sums.sum().detach(), counts.sum().detach()


class Pop909Loss:
    def __init__(self, velocity_weight=1.0):
        if not math.isfinite(velocity_weight) or velocity_weight < 0:
            raise PipelineError('velocity_weight must be finite and nonnegative')
        self.velocity_weight = velocity_weight
        self.state_class_weights = (1., 1., 1.)
        self.style_weight = 0.0
        self.style_start, self.style_end = 0.15, 0.4
        self.style_window, self.style_beta, self.style_eps = 16, 1.0, 1.0
        self._style = None

    def compute(self, predictions, batch, *, progress=0.0, include_style=True):
        data = batch.payload
        if not isinstance(data, TensorBatch):
            raise PipelineError('Loss requires a prepared TensorBatch')
        require_pop_supervision(data)
        select = data.select & data.condition.target_mask & data.condition.valid_mask
        if not torch.equal(select, data.select) or not select.any(1).all():
            raise PipelineError('Loss selection must be nonempty inside each valid gap')
        labels = data.labels[select]
        eligible = data.supervision_mask[select]
        owners = select.nonzero()[:, 0]
        size = len(select)
        parts, totals, counts = {}, {}, {}
        if data.condition.spec == PR_SPEC:
            for k, name in enumerate(('melody', 'bass', 'harmony', 'velocity')):
                values, total, count = _per_sample_ce(predictions[name], labels[:, k], eligible[:, k], owners, size)
                parts[name] = values.mean()
                totals[name], counts[name] = total, count
        else:
            for role, name in enumerate(('melody', 'bridge', 'piano')):
                for field, key in enumerate(('state', 'velocity')):
                    values, total, count = _per_sample_ce(predictions[key][:, role], labels[:, role, :, field],
                                                        eligible[:, role, :, field], owners, size,
                                                        self.state_class_weights if field == 0 else None)
                    part = f'{name}_{key}'
                    parts[part] = values.mean()
                    totals[part], counts[part] = total, count
        total = sum(value * (self.velocity_weight if key.endswith('_velocity') else 1.0)
                    for key, value in parts.items())
        if include_style and self.style_weight > 0:
            from .style_loss import StyleLoss
            if self._style is None:
                self._style = StyleLoss()
            weight = self.style_weight * min(1.0, max(0.0,
                (progress-self.style_start)/(self.style_end-self.style_start)))
            with torch.set_grad_enabled(torch.is_grad_enabled() and weight > 0):
                style, gram, spec = self._style(predictions, data, w=self.style_window,
                                                beta=self.style_beta, eps=self.style_eps)
            parts.update(ce=total, style=style.mean(), style_gram=gram.mean(),
                         style_spectrum=spec.mean(), style_lambda=total.new_tensor(weight))
            if weight > 0:
                total = total + weight * parts['style']
        return {'total': total, **parts, '_nll_sums': totals, '_nll_counts': counts}
