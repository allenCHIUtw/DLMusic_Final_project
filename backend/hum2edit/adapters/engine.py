"""Full-mask gap training, deterministic validation, complete engine state."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
import os
import random
from itertools import islice

import numpy as np
import torch

from hum2edit.domain import Batch, PipelineError
from hum2edit.progress import report
from hum2edit.models.rollout import POLICY_VERSION, rollout
from .tensors import tensorize, teacher_prefix, require_pop_supervision
from .tokenizer import GridInputs, GridTokenizer, PR_SPEC, PR_MASK, ROLL_MASK, vocabulary

LEGACY_TRAINING_POLICY = 'uniform-correct-prefix-next-frame-v1'
TRAINING_POLICY = 'full-mask-all-gap-frames-v1'


@dataclass(frozen=True)
class OptimizationConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    total_steps: int | None = None
    grad_clip: float = 1.0
    hum_dropout: float = 0.15
    velocity_weight: float = 1.0
    style_weight: float = 0.0
    style_start: float = 0.15
    style_end: float = 0.4
    style_window: int = 16
    style_beta: float = 1.0
    style_eps: float = 1.0
    device: str = 'auto'
    threads: int = 1
    state_class_weights: object = (1., 1., 1.)
    balance_windows: int = 256

    def __post_init__(self):
        for name in ('lr', 'weight_decay', 'grad_clip', 'velocity_weight', 'style_weight', 'hum_dropout',
                     'style_start', 'style_end', 'style_beta', 'style_eps'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise PipelineError(f'Invalid optimization.{name}')
        if self.lr <= 0 or self.grad_clip <= 0 or not 0 <= self.hum_dropout < 1:
            raise PipelineError('lr/grad_clip must be positive; hum_dropout must be in [0,1)')
        if not 0 <= self.style_start < self.style_end <= 1 or self.style_eps <= 0:
            raise PipelineError('Require 0 <= style_start < style_end <= 1 and style_eps > 0')
        if type(self.style_window) is not int or self.style_window < 0:
            raise PipelineError('style_window must be a nonnegative integer')
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise PipelineError('warmup_steps must be a nonnegative integer')
        if self.total_steps is not None and (type(self.total_steps) is not int or self.total_steps <= 0):
            raise PipelineError('total_steps must be a positive integer')
        if type(self.threads) is not int or self.threads <= 0 or self.device not in ('auto', 'cpu', 'cuda'):
            raise PipelineError('Invalid device/threads')
        weights = self.state_class_weights
        if weights != 'train-balanced':
            if (not isinstance(weights, (tuple, list)) or len(weights) != 3
                    or any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0
                           for w in weights)):
                raise PipelineError('state_class_weights must be three positive numbers or train-balanced')
        if type(self.balance_windows) is not int or self.balance_windows <= 0:
            raise PipelineError('balance_windows must be a positive integer')


def _json_value(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def note_scores(generated, reference):
    """Exact grid pitch/onset/offset multiset matching, ignoring role and velocity."""
    from collections import Counter
    def keys(segment):
        return Counter((n.pitch, round(n.start * 4), round((n.start+n.duration) * 4)) for n in segment.notes)
    a, b = keys(generated), keys(reference)
    return sum((a & b).values()), sum(a.values()), sum(b.values())


def generated_metrics(condition, generated, labels):
    """Decode complete B with visible boundary state before comparing notes."""
    from hum2edit.domain import Encoded
    codec = GridTokenizer()
    f1s, melody_f1s, accompaniment_f1s, onsets, sustains, sounding, accurate = [], [], [], [], [], [], []
    for b, layout in enumerate(condition.layouts):
        valid = condition.valid_mask[b].cpu().numpy()
        target = condition.target_mask[b].cpu().numpy()
        source = condition.music[b].cpu().numpy().copy()
        source[target] = labels[b].cpu().numpy()[target]
        actual = generated.music[b].cpu().numpy()
        hum = condition.humming[b].cpu().numpy()
        duration = (layout.gap_end - layout.gap_start) / 4
        def decode(music):
            values = GridInputs(music, hum, valid, target, layout, {})
            return codec.decode(Encoded(values, valid, condition.spec), duration)
        pred, ref = decode(actual), decode(source)
        tp, npred, nref = note_scores(pred, ref)
        f1s.append(2 * tp / (npred + nref) if npred+nref else 1.0)
        for only_melody, results in ((True, melody_f1s), (False, accompaniment_f1s)):
            def subset(segment):
                track = next(r.track for r in segment.track_roles if r.role == 'MELODY')
                return replace(segment, notes=tuple(n for n in segment.notes if (n.track == track) == only_melody))
            hit, pn, rn = note_scores(subset(pred), subset(ref))
            results.append(2 * hit / (pn+rn) if pn+rn else 1.0)
        if condition.spec != PR_SPEC:
            p, r = actual[target, ..., 0], source[target, ..., 0]
            # Positive-state metrics expose an all-OFF collapsed roll prediction.
            onsets.append(2 * ((p == 1) & (r == 1)).sum() / max(1, (p == 1).sum() + (r == 1).sum()))
            sustains.append(2 * ((p == 2) & (r == 2)).sum() / max(1, (p == 2).sum() + (r == 2).sum()))
            sounding.append(2 * ((p > 0) & (r > 0)).sum() / max(1, (p > 0).sum() + (r > 0).sum()))
            accurate.append(float((p == r).mean()))
    out = {'generated_note_f1': float(np.mean(f1s)),
           'generated_melody_note_f1': float(np.mean(melody_f1s)),
           'generated_accompaniment_note_f1': float(np.mean(accompaniment_f1s))}
    if onsets:
        out.update(generated_onset_f1=float(np.mean(onsets)),
                   generated_sustain_f1=float(np.mean(sustains)),
                   generated_sounding_f1=float(np.mean(sounding)), generated_state_accuracy=float(np.mean(accurate)))
    return out


class TorchTrainingEngine:
    def __init__(self, data=None, batch_builder=None):
        self.data, self.batch_builder = data, batch_builder
        self.step = 0

    def initialize(self, config, model, losses):
        self.config, self.model, self.losses = config, model, losses
        self.options = OptimizationConfig(**config.adapter_options.get('optimization', {}))
        from .chords import ChordConfig
        self.chords = ChordConfig.from_options(config.adapter_options)
        # cuBLAS requires this before CUDA work when deterministic algorithms
        # are enabled. Preserve an explicit caller setting.
        if self.options.device != 'cpu':
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.set_num_threads(self.options.threads)
        random.seed(config.seed)
        np.random.seed(config.seed % 2**32)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        torch.use_deterministic_algorithms(True)
        device = self.options.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            raise PipelineError('CUDA requested but unavailable')
        hardware = f' ({torch.cuda.get_device_name()})' if device == 'cuda' else ''
        report(f"Model: device={device}{hardware} requested={self.options.device} threads={self.options.threads}")
        network_options = dict(config.adapter_options.get('network', {}))
        if network_options.get('chord_condition', self.chords.enabled) != self.chords.enabled:
            raise PipelineError('network.chord_condition must agree with chords.enabled')
        network_options['chord_condition'] = self.chords.enabled
        model.configure(config.spec, network_options, device, config.adapter_options.get('generation', {}))
        report(f"Model: parameters={sum(p.numel() for p in model.network.parameters()):,}; "
               f"state weights={self.options.state_class_weights} (TRAIN calibration if train-balanced)")
        losses.velocity_weight = self.options.velocity_weight
        for name in ('style_weight', 'style_start', 'style_end', 'style_window', 'style_beta', 'style_eps'):
            setattr(losses, name, getattr(self.options, name))
        self.balance = self._class_balance()
        losses.state_class_weights = self.balance['weights']
        self.optimizer = torch.optim.AdamW(model.network.parameters(), lr=self.options.lr,
                                           weight_decay=self.options.weight_decay)
        if self.options.total_steps is not None:
            self.total_steps = self.options.total_steps
        elif self.data is not None and self.data.windows:
            size = len(self.data.windows['train'])
            limit = config.adapter_options.get('max_windows_per_split', {}).get('train', size)
            self.total_steps = config.epochs * math.ceil(min(size, limit) / self.data.batch_size)
        else:
            raise PipelineError('Set optimization.total_steps when using an external data module')
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_scale)
        self.prefix_rng = torch.Generator(device='cpu').manual_seed(config.seed)
        self.condition_rng = torch.Generator(device='cpu').manual_seed(config.seed + 1)
        self.step = 0
        self.metadata = self._metadata()
        report(f"Optimizer: AdamW lr={self.options.lr:g} warmup_steps={self.options.warmup_steps} "
               f"total_steps={self.total_steps}; effective state weights={self.balance['weights']}")

    def _class_balance(self):
        if self.config.spec == PR_SPEC:
            if self.options.state_class_weights == 'train-balanced':
                raise PipelineError('train-balanced state loss is only supported for piano roll')
            return {'weights': [1., 1., 1.], 'source': 'not-applicable'}
        if self.options.state_class_weights != 'train-balanced':
            return {'weights': list(self.options.state_class_weights), 'source': 'configured'}
        if self.data is None or self.batch_builder is None:
            raise PipelineError('TRAIN data and batch builder are required to calibrate state weights')
        count = np.zeros(3, dtype=np.int64)
        sample_ids = []
        limit = min(self.options.balance_windows, self.data.limits.get('train', self.options.balance_windows))
        for index, sample in enumerate(islice(self.data.examples('train', 1, self.config.seed), limit)):
            batch = self.batch_builder.build(Batch((sample,), 1), split='train', epoch=1,
                                             seed=self.config.seed, batch_index=index, spec=self.config.spec)
            encoded = batch.payload[0]
            states = encoded.labels[..., 0][encoded.supervision_mask[..., 0]]
            count += np.bincount(states, minlength=3)
            sample_ids.append(sample.sample_id)
        if not sample_ids:
            raise PipelineError('No TRAIN windows available for state-weight calibration')
        # Inverse TRAIN frequency, scaled so the most frequent class has weight 1.
        weights = count.max() / count.clip(min=1).astype(float)
        return {'weights': weights.tolist(), 'counts': count.tolist(), 'source': 'train-only',
                'sample_ids': sample_ids, 'epoch': 1, 'seed': self.config.seed}

    def _lr_scale(self, step):
        warmup = self.options.warmup_steps
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step-warmup) / max(1, self.total_steps-warmup))))

    def _metadata(self):
        options = dict(self.config.adapter_options)
        # Explicitly disabling chords is equivalent to omitting the new option;
        # preserve resume compatibility with existing no-chord runs.
        if not self.chords.enabled:
            options.pop('chords', None)
        # Runtime performance controls do not change training tensors, RNG,
        # optimization, or checkpoint selection on full validation loss.
        for name in ('song_cache_size', 'validation'):
            options.pop(name, None)
        # Compare effective contents as well as paths: a mutable fit file is not provenance.
        noise = getattr(self.batch_builder, 'humming_condition_builder', None)
        humming = ({'theta': noise.theta, 'parameter_source': noise.parameter_source,
                    'parameter_sha256': noise.parameter_sha256, 'enabled': noise.enabled,
                    'train_sigma': noise.train_sigma, 'evaluation_sigma': noise.evaluation_sigma}
                   if noise is not None and hasattr(noise, 'theta') else None)
        augmenter = getattr(self.batch_builder, 'midi_augmenter', None)
        augmentation = (augmenter.policy(self.config.spec)
                        if augmenter is not None and hasattr(augmenter, 'policy') else None)
        manifest = getattr(self.data, 'manifest', None)
        dataset = None
        if manifest:
            assignments = [(r['song_id'], r.get('group_id'), r.get('split')) for r in manifest['records']]
            dataset = {'version': manifest['version'], 'fingerprint': manifest['fingerprint'],
                       'assignments': assignments}
        style_metadata = {}
        if self.options.style_weight > 0:
            from .style_loss import STYLE_VERSION
            style_metadata = {'style_loss': {'version': STYLE_VERSION,
                'features': ('pr-three-stream-onset' if self.config.spec == PR_SPEC else 'roll-role-pc-presence-onset'),
                'validation_weight': 'maximum', 'prefix_diagnostic': 'ce-only',
                **{name: getattr(self.options, name) for name in (
                    'style_weight', 'style_start', 'style_end', 'style_window', 'style_beta', 'style_eps')}}}
        if self.chords.enabled:
            from .chords import CHORD_POLICY
            style_metadata['effective_chords'] = {'policy': CHORD_POLICY, 'encoding': 'pcset',
                'dropout': self.chords.dropout, 'scope': 'B', 'source': 'dataset_annotation',
                'evaluation': 'paired-on-off', 'selection': 'mean-on-off-loss'}
        return _json_value({**style_metadata, 'spec': asdict(self.config.spec), 'vocabulary': vocabulary(self.config.spec),
                            'network': asdict(self.model.network.config), 'training_policy': TRAINING_POLICY,
                            'rollout_policy': POLICY_VERSION, 'generation': asdict(self.model.generation),
                            'seed': self.config.seed, 'total_steps': self.total_steps,
                            'state_balance': self.balance,
                            'options': options, 'effective_humming': humming,
                            'effective_augmentation': augmentation, 'dataset': dataset,
                            'data_root': self.config.data_root.resolve(),
                            'selection_metric': self.config.selection_metric, 'minimize': self.config.minimize})

    def _counts(self, data, validation=False):
        result = []
        for sample_id, length in zip(data.sample_ids, data.condition.target_mask.sum(1).tolist()):
            if validation:
                seed = int(self.config.adapter_options.get('evaluation_seed', 0))
                digest = sha256(f'{seed}:prefix:{sample_id}'.encode()).digest()
                generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big'))
            else:
                generator = self.prefix_rng
            result.append(int(torch.randint(length, (), generator=generator)))
        return result

    def _loss(self, data, *, validation=False, include_style=True):
        batch = Batch(data, len(data.sample_ids))
        kwargs = {} if include_style else {'include_style': False}
        return self.losses.compute(self.model.forward(batch), batch,
                                   progress=1.0 if validation else self.step/self.total_steps, **kwargs)

    @staticmethod
    def _report(loss):
        return {'loss': float(loss['total'].detach()),
                **{key: float(value.detach()) for key, value in loss.items() if key not in ('total',) and not key.startswith('_')}}

    def train_step(self, batch):
        if self.step >= self.total_steps:
            raise PipelineError('Scheduler horizon exhausted; configure sufficient total_steps before training')
        data = tensorize(batch, self.model.device)
        require_pop_supervision(data)
        # tensorize starts with the complete gap masked and selected. Labels are
        # never copied into training inputs; every valid gap frame receives CE.
        if not torch.equal(data.select, data.condition.target_mask) or data.prefix_mask.any():
            raise PipelineError('Full-mask training requires the entire masked gap, without a clean prefix')
        mask_ids = torch.as_tensor(PR_MASK if data.condition.spec == PR_SPEC else ROLL_MASK,
                                   device=self.model.device)
        if not torch.all(data.condition.music[data.select] == mask_ids):
            raise PipelineError('Full-mask training inputs contain unmasked target tokens')
        hum_on = torch.rand(len(data.sample_ids), generator=self.condition_rng) >= self.options.hum_dropout
        data = replace(data, hum_on=hum_on.to(self.model.device))
        if self.chords.enabled:
            chord_on = torch.rand(len(data.sample_ids), generator=self.condition_rng) >= self.chords.dropout
            data = replace(data, chord_on=chord_on.to(self.model.device))
        self.model.network.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(data)
        if not torch.isfinite(loss['total']):
            raise PipelineError('Nonfinite training loss')
        loss['total'].backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.network.parameters(), self.options.grad_clip,
                                              error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return {**self._report(loss), 'grad_norm': float(norm)}

    @torch.no_grad()
    def validation_loss_step(self, batch):
        data = tensorize(batch, self.model.device)
        require_pop_supervision(data)
        self.model.network.eval()
        full = self._loss(data, validation=True)
        prefix = teacher_prefix(data, self._counts(data, validation=True))
        out = self._report(full)
        out['all_mask_loss'] = float(full['total'])
        # Prefix predicts only one frame: it cannot represent a whole-gap style
        # distribution. Preserve this diagnostic as CE only, without hidden B.
        out['prefix_loss'] = float(self._loss(prefix, include_style=False)['total'])
        if self.chords.enabled:
            off = replace(data, chord_on=torch.zeros(len(data.sample_ids), dtype=torch.bool, device=self.model.device))
            dropped = self._report(self._loss(off, validation=True))
            out.update({f'chord_on_{key}': value for key, value in self._report(full).items()})
            out.update({f'chord_off_{key}': value for key, value in dropped.items()})
            # Select on both operating modes; generation metrics never affect loss.
            out['loss'] = out['all_mask_loss'] = (out['chord_on_loss'] + out['chord_off_loss']) / 2
        return out

    @torch.no_grad()
    def generation_step(self, batch):
        data = tensorize(batch, self.model.device)
        require_pop_supervision(data)
        self.model.network.eval()
        generated = rollout(self.model.network, data.condition,
                            seed=self.config.adapter_options.get('evaluation_seed', 0), options=self.model.generation)
        metrics = generated_metrics(data.condition, generated, data.labels)
        if self.chords.enabled:
            off = torch.zeros(len(data.sample_ids), dtype=torch.bool, device=self.model.device)
            dropped = rollout(self.model.network, data.condition, chord_on=off,
                seed=self.config.adapter_options.get('evaluation_seed', 0), options=self.model.generation)
            other = generated_metrics(data.condition, dropped, data.labels)
            metrics.update({f'chord_on_{key}': value for key, value in list(metrics.items())})
            metrics.update({f'chord_off_{key}': value for key, value in other.items()})
            target = data.condition.target_mask
            available = data.condition.chord_available
            metrics['chord_coverage'] = (float((available & target).sum(1).div(target.sum(1)).mean())
                                          if available is not None else 0.0)
        return metrics

    def validation_step(self, batch):
        return {**self.validation_loss_step(batch), **self.generation_step(batch)}
