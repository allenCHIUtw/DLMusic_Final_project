"""Independent enumeration, reference parity, integration, and resume coverage."""
import ast
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
torch.set_num_threads(1)

from hum2edit.adapters.style_loss import StyleLoss, _roll_terms, _spectrum, analysis_window
from hum2edit.adapters.engine import OptimizationConfig, TorchTrainingEngine
from hum2edit.adapters.losses import Pop909Loss
from hum2edit.adapters.model import TorchInfillingModel
from hum2edit.adapters.tensors import tensorize, teacher_prefix
from hum2edit.adapters.tokenizer import PR_SPEC, ROLL_SPEC
from hum2edit.domain import Batch, PipelineError, TrainingState
from test_numerical_training import engine, tokens


@pytest.fixture(scope='module')
def original():
    # Execute only the unmodified definitions: no unavailable dataloader imports,
    # sys.path mutation, training, or downloaded dependencies.
    path = Path(__file__).resolve().parents[1]/'artifacts/pr1_comparison/reference/models/style_loss_v3.py'
    tree = ast.parse(path.read_text())
    definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = dict(torch=torch, math=math, N_OUT=(130, 130, 4096, 9), MEL=0, BASS=1, HARM=2)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def independent_pr(tokens):
    """Token -> features with no use of the production feature/moment code."""
    pc = torch.zeros((*tokens.shape[:-1], 12), dtype=torch.float64)
    on = []
    for stream in (0, 1):
        x = tokens[..., stream]
        active = x < 128
        pc += torch.nn.functional.one_hot(x.clamp_max(127) % 12, 12) * active[..., None]
        on.append(active)
    h = tokens[..., 2]
    pc += ((h[..., None] >> torch.arange(12)) & 1)
    on.append(h != 0)
    return pc, torch.stack(on, -1).double()


def test_original_formula_matches_exhaustive_distribution(original):
    # Six independent binary token choices => exactly 64 outcomes, no MC noise.
    choices = ((60, 128), (48, 49), (0, (1 << 0) | (1 << 4)))
    probabilities = torch.tensor([[.25, .6, .3], [.7, .4, .8]], dtype=torch.float64)
    target = torch.tensor([[[60, 48, 17, 8], [128, 49, 0, 8]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    logits = []
    for k, n in enumerate((130, 130, 4096)):
        p = torch.zeros(2, n, dtype=torch.float64)
        p[:, choices[k][0]] = probabilities[:, k]
        p[:, choices[k][1]] = 1-probabilities[:, k]
        logits.append(p.log())
    outcomes, weights = [], []
    for bits in product((0, 1), repeat=6):
        x = target[0].clone()
        prob = 1.
        for t in range(2):
            for k in range(3):
                bit = bits[t*3+k]
                x[t, k] = choices[k][bit]
                prob *= probabilities[t, k] if bit == 0 else 1-probabilities[t, k]
        outcomes.append(x)
        weights.append(prob)
    weight = torch.stack(weights)
    pc, on = independent_pr(torch.stack(outcomes))
    ref_pc, ref_on = independent_pr(target)
    g = torch.einsum('bti,btj->bij', pc, pc)/2
    gref = torch.einsum('bti,btj->bij', ref_pc, ref_pc)/2
    expected_gram = ((g-gref).square().sum((-1, -2))*weight).sum()
    spectra = torch.fft.rfft(on.transpose(1, 2)).abs().square()
    expected_spectrum = (spectra*weight[:, None, None]).sum(0)
    ref_spectrum = torch.fft.rfft(ref_on.transpose(1, 2)).abs().square()[0]
    spec = ((1+expected_spectrum).log()-(1+ref_spectrum).log()).square().mean()
    feat = original['StyleFeatures']().double()
    _, gram, rhythm = original['style_loss'](feat, logits, target, mask, w=0)
    torch.testing.assert_close(gram[0], expected_gram, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(rhythm[0], spec, atol=1e-12, rtol=1e-12)
    # The PR intentionally compares log(E[S]); it is not E[log-spectrum error].
    sample_errors = ((1+spectra).log()-(1+ref_spectrum).log()).square().mean((1, 2))
    assert abs(float((sample_errors*weight).sum()-spec)) > .01


@pytest.mark.parametrize('lengths', [(7, 10), (16, 32), (1, 2)])
def test_fft_matches_original_dft_and_gradients(original, lengths):
    torch.manual_seed(9)
    on = torch.rand(2, max(lengths)+4, 3, dtype=torch.float64, requires_grad=True)
    lo = torch.tensor([1, 2])
    length = torch.tensor(lengths)
    t = torch.arange(on.shape[1])
    wt = (t >= lo[:, None]) & (t < (lo+length)[:, None])
    old = original['_spectrum'](on, wt, lo, length)
    new = _spectrum(on, wt, lo, length)
    for a, b in zip(old[1:], new[1:]):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    valid = new[2][:, None]
    torch.testing.assert_close(old[0]*valid, new[0]*valid, atol=1e-10, rtol=1e-10)
    a = torch.autograd.grad((old[0]*valid).sum(), on, retain_graph=True)[0]
    b = torch.autograd.grad((new[0]*valid).sum(), on)[0]
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('w', [0, 6, 16])
def test_new_pr_matches_original_without_padding(original, w):
    data = tensorize(Batch((tokens(),), 1))
    logits = {key: torch.randn(16, n, requires_grad=True) for key, n in
              (('melody', 130), ('bass', 130), ('harmony', 4096), ('velocity', 9))}
    target = data.condition.music.clone()
    target[data.select] = data.labels[data.select]
    expected = original['style_loss'](original['StyleFeatures'](), list(logits.values()),
                                      target, data.select, w=w)
    actual = StyleLoss()(logits, data, w=w)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=5e-5, rtol=2e-5)
    grad_old = torch.autograd.grad(expected[0].sum(), tuple(logits.values())[:3], retain_graph=True)
    grad_new = torch.autograd.grad(actual[0].sum(), tuple(logits.values())[:3])
    for a, b in zip(grad_old, grad_new):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)


def test_mixed_lengths_clipped_context_and_batch_independence(original):
    torch.manual_seed(23)
    target = torch.stack([torch.randint(0, 130, (2, 15)), torch.randint(0, 130, (2, 15)),
                          torch.randint(0, 4096, (2, 15)), torch.zeros(2, 15, dtype=torch.long)], -1)
    valid = torch.arange(15)[None] < torch.tensor([9, 15])[:, None]
    mask = torch.zeros_like(valid)
    mask[0, 1:3], mask[1, 7:12] = True, True
    music = target.clone()
    music[mask] = torch.tensor([130, 130, 4096, 9])
    music[~valid] = torch.tensor([131, 131, 4097, 10])
    labels = torch.full_like(target, 999999)
    labels[mask] = target[mask]
    data = SimpleNamespace(condition=SimpleNamespace(music=music, valid_mask=valid, target_mask=mask,
                                                    spec=PR_SPEC), labels=labels, select=mask)
    pred = {k: torch.randn(7, n) for k, n in (('melody', 130), ('bass', 130), ('harmony', 4096))}
    batch_result = StyleLoss()(pred, data, w=4)
    offset = 0
    for b, count in enumerate((2, 5)):
        n = int(valid[b].sum())
        expected = original['style_loss'](original['StyleFeatures'](),
            [p[offset:offset+count] for p in pred.values()], target[b:b+1, :n], mask[b:b+1, :n], w=4)
        for actual, reference in zip(batch_result, expected):
            torch.testing.assert_close(actual[b], reference[0], atol=1e-4, rtol=2e-5)
        offset += count


def test_window_rejects_noncontiguous_or_empty_masks():
    valid = torch.ones(1, 5, dtype=torch.bool)
    for mask in (torch.zeros_like(valid), torch.tensor([[True, False, True, False, False]])):
        with pytest.raises(PipelineError):
            analysis_window(mask, valid, 1)


def test_roll_moments_match_exact_enumeration():
    # Octave duplicates within a role, and several roles/pitch classes.
    cells = ((0, 0, 60), (0, 0, 72), (1, 1, 64), (1, 2, 67))
    probabilities = (.3, .6, .2, .8)
    logits = torch.full((2, 3, 128, 3), -torch.inf)
    logits[..., 0] = 0
    for (t, r, p), q in zip(cells, probabilities):
        logits[t, r, p, 0] = math.log(1-q)
        logits[t, r, p, 1] = math.log(q)
    mask = torch.ones(1, 2, dtype=torch.bool)
    target = torch.zeros(1, 2, 3, 128, 2, dtype=torch.long)
    ea, es2, on = _roll_terms(target, mask, logits)
    expected_a, expected_s2 = torch.zeros_like(ea), torch.zeros_like(es2)
    expected_on = torch.zeros_like(on)
    for bits in product((0, 1), repeat=len(cells)):
        pc = torch.zeros(1, 2, 3, 12)
        role_on = torch.zeros(1, 2, 3)
        weight = 1.
        for (t, r, p), q, bit in zip(cells, probabilities, bits):
            if bit:
                pc[0, t, r, p % 12] = 1
                role_on[0, t, r] = 1
            weight *= q if bit else 1-q
        c = pc.sum(2)
        a = c[..., :, None]*c[..., None, :]
        expected_a += weight*a
        expected_s2 += weight*a.square().sum((-1, -2))
        expected_on += weight*role_on
    torch.testing.assert_close(ea, expected_a)
    torch.testing.assert_close(es2, expected_s2)
    torch.testing.assert_close(on, expected_on)


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_truth_zero_gradients_padding_and_label_isolation(tmp_path, spec):
    trainer, _ = engine(tmp_path, spec)
    a = tensorize(Batch((tokens(spec),), 1))
    padded = tensorize(Batch((tokens(spec, pad_to=80),), 1))
    labels = a.labels[a.select]
    if spec == PR_SPEC:
        pred = {k: torch.full((16, n), -80.).scatter(1, labels[:, i:i+1], 80.)
                for i, (k, n) in enumerate((('melody', 130), ('bass', 130), ('harmony', 4096), ('velocity', 9)))}
    else:
        pred = {'state': torch.full((16, 3, 128, 3), -80.).scatter(-1, labels[..., 0, None], 80.)}
    module = StyleLoss()
    zero = module(pred, a)
    assert all(x.abs().max() < 1e-6 for x in zero)
    pred = trainer.model.forward(Batch(a, 1))
    before = a.condition.music.clone()
    result = module(pred, a)
    other = module(pred, padded)
    for x, y in zip(result, other):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
    changed = a.labels.clone()
    changed[~a.condition.target_mask] = 999999
    for x, y in zip(result, module(pred, replace(a, labels=changed))):
        torch.testing.assert_close(x, y)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        low_precision = {key: value.bfloat16() for key, value in pred.items()}
        mixed = module(low_precision, a)[0]
    assert mixed.dtype == torch.float32 and torch.isfinite(mixed).all()
    result[0].mean().backward()
    if spec == PR_SPEC:
        assert all(trainer.model.network.heads[i].weight.grad.abs().sum() > 0 for i in range(3))
        assert trainer.model.network.heads[3].weight.grad is None
    else:
        assert all(head.weight.grad.abs().sum() > 0 for head in trainer.model.network.state_heads)
    assert torch.equal(before, a.condition.music)
    with pytest.raises(PipelineError, match='complete gap'):
        module(pred, teacher_prefix(a, [0]))


def style_engine(tmp_path, spec=PR_SPEC, device='cpu'):
    _, config = engine(tmp_path, spec)
    options = {**config.adapter_options['optimization'], 'style_weight': .05, 'device': device}
    config = replace(config, adapter_options={**config.adapter_options, 'optimization': options})
    trainer = TorchTrainingEngine()
    trainer.initialize(config, TorchInfillingModel(), Pop909Loss())
    return trainer, config


@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_schedule_stationary_validation_and_exact_resume(tmp_path, spec):
    from hum2edit.adapters.checkpoints import TorchCheckpoints
    trainer, config = style_engine(tmp_path, spec)
    data = tensorize(Batch((tokens(spec),), 1))
    pred = trainer.model.forward(Batch(data, 1))
    for progress, expected in ((0, 0), (.15, 0), (.275, .025), (.4, .05), (1, .05)):
        loss = trainer.losses.compute(pred, Batch(data, 1), progress=progress)
        assert float(loss['style_lambda']) == pytest.approx(expected)
        torch.testing.assert_close(loss['total'], loss['ce'] + expected*loss['style'])
    trainer.step = 200  # Beyond ramp, exercise real style gradients and resume.
    trainer.train_step(Batch(data, 1))
    metrics = trainer.validation_loss_step(Batch(data, 1))
    assert metrics['style_lambda'] == pytest.approx(.05)
    assert metrics['prefix_loss'] >= 0 and metrics['style'] > 0
    # Evaluation objective does not drift with optimizer progress.
    trainer.step = 0
    again = trainer.validation_loss_step(Batch(data, 1))
    assert again == metrics
    trainer.step = 201
    store = TorchCheckpoints()
    path = tmp_path/'style.pt'
    store.save(path, trainer, config, TrainingState())
    TorchInfillingModel().load(path, spec)  # No inference architecture change.
    expected = trainer.train_step(Batch(data, 1))
    weights = {k: v.clone() for k, v in trainer.model.network.state_dict().items()}
    resumed, _ = style_engine(tmp_path, spec)
    store.restore(path, resumed, config)
    assert resumed.train_step(Batch(data, 1)) == expected
    for key, value in weights.items():
        torch.testing.assert_close(value, resumed.model.network.state_dict()[key], atol=0, rtol=0)
    assert resumed.metadata['style_loss']['version']
    changed, _ = style_engine(tmp_path, spec)
    changed.metadata['style_loss']['style_beta'] = 2.
    with pytest.raises(PipelineError, match='metadata mismatch'):
        store.restore(path, changed, config)


@pytest.mark.parametrize('options', [dict(style_weight=-1), dict(style_start=.4, style_end=.2),
    dict(style_end=1.1), dict(style_window=-1), dict(style_window=True), dict(style_eps=0),
    dict(style_beta=float('nan')), dict(style_start=True)])
def test_rejects_invalid_settings(options):
    with pytest.raises(PipelineError):
        OptimizationConfig(**options)


def test_disabled_style_does_no_feature_work(tmp_path):
    trainer, _ = engine(tmp_path)
    metrics = trainer.train_step(Batch((tokens(),), 1))
    assert trainer.losses._style is None
    assert 'style' not in metrics and 'style_loss' not in trainer.metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('spec', [PR_SPEC, ROLL_SPEC])
def test_cuda_update_and_bfloat16_features(tmp_path, spec):
    trainer, _ = style_engine(tmp_path, spec, device='cuda')
    trainer.step = 200
    data = tensorize(Batch((tokens(spec, pad_to=80),), 1), 'cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = trainer.model.forward(Batch(data, 1))
        loss = trainer.losses.compute(pred, Batch(data, 1), progress=1.)
    assert loss['style'].dtype == torch.float32
    assert torch.isfinite(loss['style'])
    loss['total'].backward()
    for p in trainer.model.network.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()
    metrics = trainer.train_step(Batch(data, 1))
    assert metrics['style_lambda'] == pytest.approx(.05)
