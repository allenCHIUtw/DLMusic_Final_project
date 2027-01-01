"""Shared raw-note augmentation and continuous PR-style parametric humming."""
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

from hum2edit.domain import HummingCondition, PipelineError, Segment
from .humming_core import HOLD, REST, hum_features, simulate_hum

DEFAULT_THETA = {
    'transpose': 6, 'tune': .25, 'compress': .10, 'octave': .03, 'note': .30,
    'drift': .40, 'drift_steps': 32, 'within': .15, 'jitter': .25, 'drop': .08,
    'split': .08, 'unvoiced': .05, 'gap': .30, 'onset_miss': .10,
}
PROBABILITIES = {'octave', 'jitter', 'drop', 'split', 'unvoiced', 'gap', 'onset_miss'}


def sub_seed(seed, stage):
    return int.from_bytes(sha256(f'{seed}:{stage}'.encode()).digest()[:8], 'big')


def _number(value, name, low=0, high=float('inf')):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not low <= value <= high:
        raise PipelineError(f'Invalid {name}: expected finite number in [{low}, {high}]')
    return value


def load_theta(path=None):
    """Accept PR fit output {theta: ...} or a partial plain theta mapping.

    Missing keys inherit the preset; unknown keys fail. Loading never performs fitting.
    A SHA256 identifies the exact external artifact, without claiming how it was fitted.
    """
    theta = dict(DEFAULT_THETA)
    fingerprint = None
    if path is not None:
        content = Path(path).read_bytes()
        fingerprint = sha256(content).hexdigest()
        data = json.loads(content)
        if not isinstance(data, dict):
            raise PipelineError('fit.json must be an object')
        # Reject explicitly declared TEST fitting provenance, if present.
        for key in ('split', 'fit_split'):
            if str(data.get(key, '')).lower() in ('test', 'validation', 'valid'):
                raise PipelineError('Noise parameter fitting must use TRAIN only')
        params = data.get('theta', data)
        if not isinstance(params, dict) or set(params) - set(theta):
            raise PipelineError('Unknown or invalid theta parameters')
        theta.update(params)
    for key, value in theta.items():
        _number(value, key, high=1 if key in PROBABILITIES or key == 'compress' else float('inf'))
    for key in ('transpose', 'drift_steps'):
        if type(theta[key]) is not int or not 0 <= theta[key] <= (128 if key == 'transpose' else 4096):
            raise PipelineError(f'{key} must be a bounded nonnegative integer')
    return theta, fingerprint


def clean_melody_tokens(melody):
    """Highest onset per cell, onset overrides inherited carry; later onset truncates.

    Independent of the chosen music representation. Inherited B-start note has no onset.
    """
    from .tokenizer import _grid_length, _quantize
    notes, _ = _quantize(Segment(melody.notes, melody.duration, melody.ties_in, melody.ties_out))
    tokens = np.full(_grid_length(melody.duration), REST, dtype=np.int64)
    winners = {}
    for n in notes:
        prior = winners.get(n.start)
        if prior is None or (prior.tied and not n.tied) or (prior.tied == n.tied and n.note.pitch > prior.note.pitch):
            winners[n.start] = n
    lead = None
    for start, n in sorted(winners.items()):
        tokens[start:] = REST
        tokens[start:n.end] = HOLD
        if n.tied:
            lead = n.note.pitch
        else:
            tokens[start] = n.note.pitch
    return tokens, lead


def condition_features(condition):
    pitch = np.array([np.nan if p is None else p for p in condition.pitch], dtype=float)
    return hum_features(pitch, np.asarray(condition.onset, dtype=bool))


class ParametricHummingBuilder:
    def __init__(self, **options):
        self.configure(options)

    def configure(self, options):
        allowed = {'fit_path', 'train_sigma', 'evaluation_sigma', 'enabled'}
        if set(options) - allowed:
            raise PipelineError('Unknown humming options')
        self.enabled = options.get('enabled', True)
        if type(self.enabled) is not bool:
            raise PipelineError('humming.enabled must be boolean')
        self.theta, self.parameter_sha256 = load_theta(options.get('fit_path'))
        self.parameter_source = 'external-theta' if self.parameter_sha256 else 'preset-unfitted'
        interval = options.get('train_sigma', [0., 2.])
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise PipelineError('train_sigma must be [minimum, maximum]')
        self.train_sigma = tuple(_number(v, 'train_sigma') for v in interval)
        if self.train_sigma[0] > self.train_sigma[1]:
            raise PipelineError('train_sigma minimum exceeds maximum')
        self.evaluation_sigma = _number(options.get('evaluation_sigma', 1.), 'evaluation_sigma')

    def build(self, melody, *, split, seed):
        if split not in ('train', 'validation', 'test'):
            raise PipelineError('Unknown humming split')
        rng_sigma = np.random.default_rng(sub_seed(seed, 'sigma'))
        sigma = float(rng_sigma.uniform(*self.train_sigma)) if split == 'train' else self.evaluation_sigma
        tokens, lead = clean_melody_tokens(melody)
        theta = self.theta if self.enabled else {**self.theta, 'transpose': 0}
        if not self.enabled:
            sigma = 0.0
        pitch, onset = simulate_hum(tokens, theta, sigma,
                                   np.random.default_rng(sub_seed(seed, 'noise')), lead)
        return HummingCondition(tuple(float(p) if np.isfinite(p) else None for p in pitch),
                                tuple(bool(o) for o in onset), melody.duration,
                                source='parametric-pr-v1' if self.enabled else 'clean-grid-v1',
                                parameter_source=self.parameter_source,
                                parameter_sha256=self.parameter_sha256, seed=seed, sigma=sigma)


class JointMidiAugmenter:
    def __init__(self, **options):
        self.configure(options)

    def configure(self, options):
        if set(options) - {'transpose', 'velocity_scale', 'enabled', 'mode', 'track_dropout'}:
            raise PipelineError('Unknown augmentation options')
        self.mode = options.get('mode', 'token')
        if self.mode not in ('token', 'retok'):
            raise PipelineError('augmentation.mode must be token or retok')
        self.enabled = options.get('enabled', True)
        if type(self.enabled) is not bool:
            raise PipelineError('augmentation.enabled must be boolean')
        shifts = options.get('transpose', [-5, 6])
        scales = options.get('velocity_scale', [.8, 1.2])
        if (not isinstance(shifts, (list, tuple)) or len(shifts) != 2
                or any(type(k) is not int or abs(k) > 127 for k in shifts) or shifts[0] > shifts[1]):
            raise PipelineError('transpose must be an ordered integer pair within -127..127')
        if not isinstance(scales, (list, tuple)) or len(scales) != 2:
            raise PipelineError('velocity_scale must be a pair')
        self.scales = tuple(_number(v, 'velocity_scale', low=1e-8) for v in scales)
        if self.scales[0] > self.scales[1]:
            raise PipelineError('velocity_scale minimum exceeds maximum')
        self.shifts = tuple(shifts)
        dropout = options.get('track_dropout', {})
        if not isinstance(dropout, dict) or set(dropout) - {'bridge', 'piano', 'both'}:
            raise PipelineError('track_dropout must contain only bridge/piano/both probabilities')
        self.track_dropout = {name: _number(dropout.get(name, 0.), f'track_dropout.{name}', high=1)
                              for name in ('bridge', 'piano', 'both')}
        if sum(self.track_dropout.values()) > 1:
            raise PipelineError('track_dropout probabilities must sum to at most 1')

    def policy(self, spec):
        from .tokenizer import PR_SPEC
        policy = {'version': 'role-preserving-transposition-v1', 'enabled': self.enabled,
                  'mode': self.mode if spec == PR_SPEC else 'fixed-track-midi',
                  'transpose': list(self.shifts), 'velocity_scale': list(self.scales)}
        if any(self.track_dropout.values()):
            policy['track_dropout'] = {**self.track_dropout, 'scope': 'abc-notes-and-ties-v1'}
        return policy

    @staticmethod
    def _without_tracks(example, tracks):
        """Empty role slots throughout A/B/C, including every boundary tie."""
        if not tracks:
            return example
        def kept(values):
            return tuple(note for note in values if note.track not in tracks)
        context = replace(example.context, **{field: kept(getattr(example.context, field))
                          for field in ('before', 'after', 'ties_before', 'ties_after',
                                        'window_ties_in', 'window_ties_out')})
        target = replace(example.target, **{field: kept(getattr(example.target, field))
                         for field in ('notes', 'ties_in', 'ties_out')})
        return replace(example, context=context, target=target)

    @staticmethod
    def _present_tracks(example):
        return {note.track for values in (
            example.context.before, example.context.after, example.target.notes,
            example.context.ties_before, example.context.ties_after,
            example.context.window_ties_in, example.context.window_ties_out,
            example.target.ties_in, example.target.ties_out) for note in values}

    def encode_augmented(self, original, augmented, humming, spec, tokenizer):
        """Keep PR stream allocation at original pitches; ROLL tracks are fixed."""
        from .tokenizer import PR_SPEC
        if not self.enabled or self.mode == 'retok' or spec != PR_SPEC:
            return tokenizer.encode_training(augmented, humming, spec)
        # Compare transposition against the same retained roles. Deleted voices must
        # not shift PR's pre-transposition pairing or reappear through boundary ties.
        if any(self.track_dropout.values()):
            present = self._present_tracks(augmented)
            dropped = {role.track for role in original.context.track_roles
                       if role.role in ('BRIDGE', 'PIANO') and role.track not in present}
            original = self._without_tracks(original, dropped)
        before = original.context.before + original.context.after + original.target.notes
        after = augmented.context.before + augmented.context.after + augmented.target.notes
        if not before:
            before = original.target.ties_in + original.target.ties_out + original.context.window_ties_in
            after = augmented.target.ties_in + augmented.target.ties_out + augmented.context.window_ties_in
        shift = after[0].pitch-before[0].pitch if before else 0
        if len(before) != len(after) or any(b.pitch-a.pitch != shift for a,b in zip(before,after)):
            raise PipelineError('Token augmentation requires a uniform, note-preserving transposition')
        return tokenizer.encode_transposed_training(augmented, humming, spec, shift)

    def augment(self, example, seed):
        if example.source != 'pop909' or example.real_humming is not None:
            raise PipelineError('Joint augmentation supports POP909 only')
        if not self.enabled:
            return example
        if any(self.track_dropout.values()):
            draw = np.random.default_rng(sub_seed(seed, 'track-dropout')).random()
            cumulative = 0.
            for name, probability in self.track_dropout.items():
                cumulative += probability
                if draw < cumulative:
                    roles = ('BRIDGE', 'PIANO') if name == 'both' else (name.upper(),)
                    tracks = {role.track for role in example.context.track_roles if role.role in roles}
                    example = self._without_tracks(example, tracks)
                    break
        context, target = example.context, example.target
        all_notes = context.before + context.after + target.notes
        tie_fields = ('ties_before', 'ties_after', 'window_ties_in', 'window_ties_out')
        all_ties = target.ties_in + target.ties_out + tuple(t for field in tie_fields for t in getattr(context, field))
        pitches = [n.pitch for n in all_notes + all_ties]
        allowed = [k for k in range(self.shifts[0], self.shifts[1] + 1)
                   if all(0 <= p + k <= 127 for p in pitches)]
        if not allowed:
            raise PipelineError('No legal transposition for all notes/ties; no notes were dropped')
        rng = np.random.default_rng(seed)
        shift = int(rng.choice(allowed))
        scale = float(rng.uniform(*self.scales))
        def notes(values):
            return tuple(replace(n, pitch=n.pitch + shift,
                                 velocity=int(np.clip(round(n.velocity * scale), 1, 127))) for n in values)
        def ties(values):
            return tuple(replace(t, pitch=t.pitch + shift) for t in values)
        chords = replace(context.chord_condition, spans=tuple(
            replace(c, root=None if c.root is None else (c.root + shift) % 12,
                    tonic=None if c.tonic is None else (c.tonic + shift) % 12)
            for c in context.chord_condition.spans), pitch_class_spans=tuple(
                replace(c, pitch_classes=tuple(sorted((pc + shift) % 12 for pc in c.pitch_classes)))
                for c in context.chord_condition.pitch_class_spans))
        updated = replace(context, before=notes(context.before), after=notes(context.after),
                          chord_condition=chords, **{field: ties(getattr(context, field)) for field in tie_fields})
        return replace(example, context=updated, target=replace(target, notes=notes(target.notes),
                       ties_in=ties(target.ties_in), ties_out=ties(target.ties_out)))
