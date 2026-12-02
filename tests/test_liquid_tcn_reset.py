"""Compare optimized prefill against the unmodified exported sequential path."""
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from rsl_rl.liquid_surrogate import LiquidConfig, LiquidSurrogate

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])


def make(device, fast, n=5, chunk=2):
    return LiquidSurrogate(LiquidConfig(bundle_path=str(
        ROOT/'container_exports/go2_hardpact_finetune_tcn_bundle')),
        n, device, .005, .02, seed=17, fast_reset=fast, reset_chunk_size=chunk)


def assert_cache(a, b, tolerance=None):
    assert a.cursor == b.cursor
    torch.testing.assert_close(a.age, b.age)
    for x, y in zip(a.caches+a.histories, b.caches+b.histories):
        if x is not None:
            # Sequence convolutions and bank GEMMs have different float32
            # reduction orders from tiny streaming batches. Check the math
            # separately at float64 precision below; never require bit parity.
            tol = tolerance if tolerance is not None else (2e-3 if x.is_cuda else 3e-5)
            torch.testing.assert_close(x, y, atol=tol, rtol=tol)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('cursor', [0, 1, 247, 501])
def test_prefill_streaming_partial_resets_and_sampling_parity(device, cursor):
    torch.set_num_threads(1)
    fast, ref = make(device, True), make(device, False)
    q = torch.tensor([[0., 0., 0., 1.]], device=device).repeat(5, 1)
    v = torch.arange(30, device=device, dtype=torch.float32).reshape(5, 6)*.013-.2
    all_rows = torch.arange(5, device=device)
    for x in (fast, ref):
        x.begin_iteration(3500)  # multiple distinct payload rows/FiLM values
        x.reset(all_rows, q, v)
        for _ in range(3):
            x.step(q, v)
        x.cache.cursor = cursor
    untouched = torch.tensor([0, 2, 3], device=device)
    snapshots = [r[untouched].clone() for r in fast.cache.caches+fast.cache.histories if r is not None]
    rows = torch.tensor([4, 1], device=device)  # shuffled partial reset
    for x in (fast, ref):
        x.reset(rows, q[rows], -v[rows])
    assert_cache(fast.cache, ref.cache)
    torch.testing.assert_close(fast.indices, ref.indices)
    torch.testing.assert_close(fast.rng.get_state(), ref.rng.get_state())
    for before, after in zip(snapshots, [r[untouched] for r in fast.cache.caches+fast.cache.histories if r is not None]):
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    for step in range(260):  # through a complete receptive-field flush
        motion = v + min(step, 8)*.01
        for x in (fast, ref):
            x.step(q, motion)
            x.complete_control(motion)
        # Explicit physical-unit bounds for float32, not a large relative
        # tolerance near zero: 0.05 N, 0.005 Nm, 50 um, 0.5 mm/s.
        tolerances = v.new_tensor([.05]*3+[.005]*3+[5e-5]*3+[5e-4]*3)
        assert ((fast.last_output-ref.last_output).abs() <= tolerances).all()
        assert ((fast.last_wrench-ref.last_wrench).abs() <= tolerances[:6]).all()
        assert_cache(fast.cache, ref.cache)
    # Empty reset is a true no-op, including sampling.
    rng = fast.rng.get_state().clone()
    fast.reset(all_rows[:0], q[:0], v[:0])
    torch.testing.assert_close(fast.rng.get_state(), rng)


def test_prefill_skips_heads_attention_and_property_reencoding():
    x = make('cpu', True)
    q = torch.tensor([[0., 0., 0., 1.]]).repeat(5, 1)
    with patch.object(x.cache.model, 'fuse', side_effect=AssertionError('unused attention')), \
         patch.object(x.cache.model, 'encode_properties', side_effect=AssertionError('bank cached')), \
         patch.object(x.cache.model.heads[0], 'forward', side_effect=AssertionError('unused head')):
        x.reset(torch.arange(5), q, torch.zeros(5, 6))
    assert x.cache.cursor == 0
    assert x.steps.eq(0).all()  # synthetic prefill never advances physical burn-in


def test_float64_prefill_math_parity():
    from rsl_rl.liquid_tcn_reset import BatchedLiquidReset
    fast, ref = make('cpu', True), make('cpu', False)
    q = torch.tensor([[0., 0., 0., 1.]], dtype=torch.float64).repeat(5, 1)
    v = torch.arange(30, dtype=torch.float64).reshape(5, 6)*.01
    for x in (fast, ref):
        x.cache.model.double()
        x.cache.invalidate()
        x.bank = x.bank.double()
        x.anchor = x.anchor.double()
        x.held = x.held.double()
    fast.reset_prefill = BatchedLiquidReset(fast.cache, fast.bank, chunk_size=2)
    for x in (fast, ref):
        x.begin_iteration(3500)
        x.cache.cursor = 179
        x.reset(torch.arange(5), q, v)
    assert_cache(fast.cache, ref.cache, tolerance=1e-10)
    for _ in range(4):
        a, av = fast.cache.step(fast.motion(q, v))
        b, bv = ref.cache.step(ref.motion(q, v))
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(av, bv)
        assert_cache(fast.cache, ref.cache, tolerance=1e-10)


def test_prefill_rejects_model_mutation_and_nonfinite_motion():
    x = make('cpu', True)
    rows = torch.arange(5)
    with pytest.raises(ValueError, match='Nonfinite'):
        x.reset_prefill.reset(rows, x.indices, torch.full((5, 15), float('nan')))
    with torch.no_grad():
        next(x.cache.model.parameters()).add_(.01)
    with pytest.raises(RuntimeError, match='changed/invalidated'):
        x.reset_prefill.reset(rows, x.indices, torch.zeros(5, 15))
