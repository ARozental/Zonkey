"""Child refinement in the sampler (Config.SAMPLE_CHILD_REFINE_*; ZonkeyLayer.generate, refine_codes)."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_dirty_gen as dg          # the small three-level CPU config and Config save / restore
from configs.default_config import Config


def _model(seed=41):
    from models.zonkey import Zonkey
    dg._small_l3_config()
    Config.SAMPLER = ["ode", "renoise", "renoise"]
    Config.SAMPLE_STEPS = [6, 8, 8]
    Config.SAMPLE_ODE_BELOW_T = [0.0, 0.15, 0.15]
    torch.manual_seed(seed)
    m = Zonkey()
    m.eval()
    return m


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_off_by_default_and_at_zero():
    keep = dg._keep()
    try:
        m = _model()
        assert Config.SAMPLE_CHILD_REFINE_BELOW_T is None
        torch.manual_seed(5)
        a = m.layers[2].generate(batch_size=3)
        for off in ([0.0, 0.0, 0.0], [None, None, None], 0.0):
            Config.SAMPLE_CHILD_REFINE_BELOW_T = off
            torch.manual_seed(5)
            assert _same(a, m.layers[2].generate(batch_size=3)), off
    finally:
        dg._restore(keep)


def test_refine_codes_keeps_shape_and_norm_and_draws_no_noise():
    keep = dg._keep()
    try:
        m = _model()
        layer = m.layers[1]
        cv, d = Config.COMPRESSION_VECTORS[1], Config.D_MODEL[1]
        codes = torch.randn(5, cv, d)
        before = codes.clone()
        torch.manual_seed(1)
        a = layer.refine_codes(codes, 0.35, 3)
        torch.manual_seed(2)
        b = layer.refine_codes(codes, 0.35, 3)
        assert a.shape == (5, cv, d) and torch.equal(codes, before)
        assert torch.allclose(a, b, atol=1e-6), "state-keeping steps draw no noise"
        assert torch.allclose(a.reshape(5, -1).norm(dim=-1), torch.full((5,), float(layer.upwards_norm)), atol=1e-3)
        assert not torch.allclose(F.normalize(a.reshape(5, -1), dim=-1), F.normalize(codes.reshape(5, -1), dim=-1), atol=1e-4)
    finally:
        dg._restore(keep)


def test_refine_children_replaces_existing_children_only():
    keep = dg._keep()
    try:
        m = _model()
        parent, lower = m.layers[2], m.layers[1]
        B, L, D = 3, Config.MAX_SEQ_LENGTHS[2], Config.D_MODEL[2]
        cv, d = Config.COMPRESSION_VECTORS[1], Config.D_MODEL[1]
        assert cv * d == D
        den = F.normalize(torch.randn(B, L, D), dim=-1) * 3.0
        isr = torch.zeros(B, L)
        isr[0, :2] = 0.9
        isr[1, :1] = 0.8                                        # three children exist
        out = parent._refine_children(den, isr, 0.35, 2, 0.5)
        mask = isr > 0.5
        assert torch.equal(out[~mask], den[~mask]), "positions that do not exist are left alone"
        assert not torch.allclose(out[mask], den[mask], atol=1e-4)
        assert torch.allclose(out[mask].norm(dim=-1), den[mask].norm(dim=-1), atol=1e-4), "a child keeps its length"
        want = lower.refine_codes(den[mask].reshape(-1, cv, d), 0.35, 2).reshape(3, -1)
        assert torch.allclose(F.normalize(out[mask], dim=-1), F.normalize(want, dim=-1), atol=1e-5)
        assert parent._refine_children(den, torch.zeros(B, L), 0.35, 2, 0.5) is den
    finally:
        dg._restore(keep)


def test_generate_refines_at_the_configured_level_and_steps_only():
    keep = dg._keep()
    try:
        m = _model()
        calls = {0: 0, 1: 0, 2: 0}
        for lv in (1, 2):
            layer = m.layers[lv]
            orig = layer._refine_children

            def spy(*a, _orig=orig, _lv=lv, **k):
                calls[_lv] += 1
                return _orig(*a, **k)
            layer._refine_children = spy
        # set for level 2 only, at every step: level 0 and level 1 sample exactly as without it
        for lv in (0, 1):
            Config.SAMPLE_CHILD_REFINE_BELOW_T = None
            torch.manual_seed(7)
            a = m.layers[lv].generate(batch_size=2)
            Config.SAMPLE_CHILD_REFINE_BELOW_T = [1.0, 0.0, 1.0]     # level 0 has no level below: ignored
            torch.manual_seed(7)
            assert _same(a, m.layers[lv].generate(batch_size=2)), lv
        assert calls == {0: 0, 1: 0, 2: 0}
        Config.SAMPLE_CHILD_REFINE_BELOW_T = None
        torch.manual_seed(7)
        plain = m.layers[2].generate(batch_size=2)
        assert calls[2] == 0
        Config.SAMPLE_CHILD_REFINE_BELOW_T = [0.0, 0.0, 1.0]
        torch.manual_seed(7)
        out = m.layers[2].generate(batch_size=2)
        assert calls[2] == Config.SAMPLE_STEPS[2] and calls[1] == 0
        assert [x.shape for x in out] == [x.shape for x in plain]
        # below a threshold: only the steps at or under it
        calls[2] = 0
        Config.SAMPLE_CHILD_REFINE_BELOW_T = [0.0, 0.0, 0.5]
        layer = m.layers[2]
        us = torch.linspace(1.0, 0.0, Config.SAMPLE_STEPS[2] + 1, dtype=torch.float64)
        ts = layer.u_to_t(us).to(torch.float32)[:-1]
        torch.manual_seed(7)
        layer.generate(batch_size=2)
        assert calls[2] == int((ts <= 0.5).sum()), (calls[2], ts.tolist())
        # switched off by a zero label or zero steps
        calls[2] = 0
        Config.SAMPLE_CHILD_REFINE_BELOW_T = [0.0, 0.0, 1.0]
        Config.SAMPLE_CHILD_REFINE_STEPS = 0
        torch.manual_seed(7)
        assert _same(plain, layer.generate(batch_size=2)) and calls[2] == 0
    finally:
        dg._restore(keep)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
