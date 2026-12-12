"""The isotropy term (Config.ISOTROPY_WEIGHT, utils/helper_functions.compute_isotropy_loss)."""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helper_functions import compute_isotropy_loss


def _unit(n, d, gen):
    return F.normalize(torch.randn(n, d, generator=gen), dim=-1)


def test_directions_of_known_clouds():
    g = torch.Generator().manual_seed(0)
    D = 64
    # every direction used alike: D directions, loss 0
    loss, dirs = compute_isotropy_loss(_unit(4000, D, g))
    assert abs(float(dirs) - D) < 0.05 * D, float(dirs)
    assert abs(float(loss)) < 0.05, float(loss)
    # a k-dimensional subspace: k directions
    k = 8
    z = torch.zeros(4000, D)
    z[:, :k] = _unit(4000, k, g)
    loss, dirs = compute_isotropy_loss(z)
    assert abs(float(dirs) - k) < 0.05 * k, float(dirs)
    assert abs(float(loss) - math.log(D / k)) < 0.05, float(loss)
    # one direction: 1, loss log D
    z = torch.ones(50, D) + 1e-4 * torch.randn(50, D, generator=g)
    loss, dirs = compute_isotropy_loss(z)
    assert abs(float(dirs) - 1.0) < 1e-3 and abs(float(loss) - math.log(D)) < 1e-3


def test_not_capped_by_the_batch():
    # 20 codes in 512 dimensions: the Gram matrix of the batch has rank < 20, the pair estimate
    # with a queue of the same cloud still reads the cloud's dimension.
    g = torch.Generator().manual_seed(1)
    D = 512
    queue = _unit(4096, D, g)
    _, dirs = compute_isotropy_loss(_unit(20, D, g), memory_queue=queue,
                                    memory_valid=torch.ones(4096, dtype=torch.bool))
    assert 0.8 * D < float(dirs) < 1.25 * D, float(dirs)


def test_unfilled_queue_rows_do_not_count():
    g = torch.Generator().manual_seed(2)
    D = 32
    z = _unit(300, D, g)
    queue = torch.zeros(500, D)
    queue[:200] = _unit(200, D, g)
    valid = queue.abs().amax(-1) > 0
    a = compute_isotropy_loss(z, memory_queue=queue, memory_valid=valid)[0]
    b = compute_isotropy_loss(z, memory_queue=queue[:200], memory_valid=valid[:200])[0]
    assert abs(float(a) - float(b)) < 1e-5


def test_a_repeated_text_weighs_once():
    g = torch.Generator().manual_seed(3)
    D = 48
    base = _unit(400, D, g)
    ids = torch.arange(400)
    ref = float(compute_isotropy_loss(base, content_ids=ids)[1])
    # text 0 occurs 300 more times (slightly different codes, as one word in several contexts)
    extra = F.normalize(base[:1] + 0.05 * torch.randn(300, D, generator=g), dim=-1)
    z = torch.cat([base, extra])
    with_ids = float(compute_isotropy_loss(z, content_ids=torch.cat([ids, torch.zeros(300, dtype=torch.long)]))[1])
    no_ids = float(compute_isotropy_loss(z)[1])
    assert abs(with_ids - ref) < 0.05 * ref, (with_ids, ref)       # weighted: unchanged
    assert no_ids < 0.5 * ref, (no_ids, ref)                        # unweighted: the repeats dominate
    # the same holds when the repeats sit in the queue
    q = float(compute_isotropy_loss(base, memory_queue=extra, memory_valid=torch.ones(300, dtype=torch.bool),
                                    content_ids=ids, memory_ids=torch.zeros(300, dtype=torch.long))[1])
    assert abs(q - ref) < 0.05 * ref, (q, ref)
    # ids < 0 mean "no id": such rows are all distinct
    neg = float(compute_isotropy_loss(base, content_ids=torch.full((400,), -1))[1])
    assert abs(neg - float(compute_isotropy_loss(base)[1])) < 1e-4


def test_gradient_reaches_the_batch_only_and_spreads_it():
    g = torch.Generator().manual_seed(4)
    D = 32
    raw = torch.zeros(200, D)
    raw[:, :4] = torch.randn(200, 4, generator=g)
    raw = (raw + 0.05 * torch.randn(200, D, generator=g)).requires_grad_(True)
    queue = F.normalize(raw.detach()[:100].clone(), dim=-1).requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.05)
    first = None
    for _ in range(100):
        loss, dirs = compute_isotropy_loss(raw, memory_queue=queue, memory_valid=torch.ones(100, dtype=torch.bool))
        if first is None:
            first = float(dirs)
            (g_raw, g_q) = torch.autograd.grad(loss, [raw, queue], allow_unused=True, retain_graph=True)
            assert g_raw is not None and float(g_raw.abs().sum()) > 0
            assert g_q is None or float(g_q.abs().sum()) == 0.0
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(dirs) > 1.5 * first, (first, float(dirs))
    assert not dirs.requires_grad


def test_three_dimensional_codes_are_flattened():
    g = torch.Generator().manual_seed(5)
    z = torch.randn(300, 4, 16, generator=g)          # [windows, CV, d] as the layer passes them
    a = compute_isotropy_loss(z)[0]
    b = compute_isotropy_loss(z.reshape(300, 64))[0]
    assert abs(float(a) - float(b)) < 1e-6


def test_in_the_model():
    """The term and the new measurements in a small three-level model on the CPU."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_swiglu_normuon as base          # stubs tensorboard when it is missing, sets the CPU config
    from configs.default_config import Config
    keep = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    try:
        from models.zonkey import (Zonkey, aggregate_leveled_losses, aggregate_progress,
                                   _as_loss_tensor, METRIC_LOSS_KEYS, EXTRA_LOSS_PREFIXES)

        def t(v):
            v = v if torch.is_tensor(v) else v.tensor
            return v if v.ndim == 0 else v.mean()

        def run(weight, diagnostics):
            base._stacked_config()
            Config.ISOTROPY_WEIGHT = weight
            torch.manual_seed(0)
            model = Zonkey()
            model.train()
            for layer in model.layers:
                layer.diagnostics_this_step = diagnostics
            torch.manual_seed(1)
            texts = torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))
            _, losses = model.forward({"full_texts": texts})
            return model, losses

        # off and no diagnostics: nothing of the term is computed; the cheap measurements are there
        _, a = run(None, False)
        levels = range(len(a))
        assert len(a) == 3
        for l in levels:
            assert "reg_isotropy_loss" not in a[l] and "metric_code_directions" not in a[l]
            assert float(t(a[l]["metric_children_per_unit"])) >= 1.0
            assert float(t(a[l]["metric_docs_dropped"])) >= 0.0
        # off, diagnostics step: the measure and the round trip are logged, no loss term
        _, b = run(None, True)
        for l in levels:
            assert "reg_isotropy_loss" not in b[l]
            assert float(t(b[l]["metric_code_directions"])) >= 1.0
            assert 0.0 <= float(t(b[l]["metric_roundtrip_angle_deg"])) <= 180.0
            assert not t(b[l]["metric_code_directions"]).requires_grad
        # on: weight * log(D / directions), with a gradient into this level's Compressor
        w = [0.05, 0.03, 0.02]
        model, c = run(w, False)
        for l in levels:
            D = Config.COMPRESSION_VECTORS[l] * Config.D_MODEL[l]
            want = w[l] * math.log(D / float(t(c[l]["metric_code_directions"])))
            assert abs(float(t(c[l]["reg_isotropy_loss"])) - want) < 1e-4, (l, want)
            params = [p for p in model.layers[l].compressor.parameters() if p.requires_grad]
            g = torch.autograd.grad(t(c[l]["reg_isotropy_loss"]), params, allow_unused=True, retain_graph=True)
            assert any(x is not None and float(x.abs().sum()) > 0 for x in g), l
        # the other terms keep their weight and loss/progress is the same sum
        assert abs(float(aggregate_progress(a)[0]) - float(aggregate_progress(c)[0])) < 1e-5
        extra = 0.0
        weights = getattr(Config, "LEVEL_LOSS_WEIGHT", None) or [1.0] * len(levels)
        for l in levels:
            n = sum(1 for k, v in c[l].items()
                    if not (k in METRIC_LOSS_KEYS or k.startswith("metric_") or k.startswith(EXTRA_LOSS_PREFIXES))
                    and _as_loss_tensor(v) is not None)
            extra += float(weights[l]) * float(t(c[l]["reg_isotropy_loss"])) / n
        diff = float(aggregate_leveled_losses(c)[0]) - float(aggregate_leveled_losses(a)[0])
        assert abs(diff - extra) < 1e-4, (diff, extra)
    finally:
        for k, v in keep.items():
            setattr(Config, k, v)


def test_floor_cuts_the_term_above_it():
    """Config.ISOTROPY_FLOOR: below the floor the term and its gradient, above it exactly nothing."""
    g = torch.Generator().manual_seed(7)
    D = 64
    z = torch.zeros(400, D)
    z[:, :8] = _unit(400, 8, g)                                   # about 8 directions
    z.requires_grad_(True)
    plain, dirs = compute_isotropy_loss(z)
    g_plain = torch.autograd.grad(plain, z)[0]
    low, dirs_low = compute_isotropy_loss(z, floor=16.0)          # the codes are below this floor
    assert abs(float(dirs_low) - float(dirs)) < 1e-6
    assert abs(float(low) - math.log(16.0 / float(dirs))) < 1e-5
    assert torch.allclose(torch.autograd.grad(low, z)[0], g_plain, atol=1e-7)
    high, _ = compute_isotropy_loss(z, floor=4.0)                 # and above this one
    assert float(high) == 0.0
    g_high = torch.autograd.grad(high, z, allow_unused=True)[0]
    assert g_high is None or float(g_high.abs().sum()) == 0.0
    for none in (None, 0, 0.0):                                   # no floor: the term as it was
        assert float(compute_isotropy_loss(z, floor=none)[0]) == float(plain)


def test_floor_in_the_model():
    """A floor far above the codes gives weight x log(floor / directions); one below them gives zero
    and no gradient; levels without a floor keep the plain term."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_swiglu_normuon as base
    from configs.default_config import Config
    keep = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    try:
        from models.zonkey import Zonkey

        def t(v):
            v = v if torch.is_tensor(v) else v.tensor
            return v if v.ndim == 0 else v.mean()

        def run(floor):
            base._stacked_config()
            Config.ISOTROPY_WEIGHT = [0.3, 0.2, 0.0]
            Config.ISOTROPY_FLOOR = floor
            torch.manual_seed(0)
            model = Zonkey()
            model.train()
            for layer in model.layers:
                layer.diagnostics_this_step = False
            torch.manual_seed(1)
            texts = torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))
            _, losses = model.forward({"full_texts": texts})
            return model, losses

        D0 = Config.COMPRESSION_VECTORS[0] * 32
        _, a = run(None)
        d0, d1 = float(t(a[0]["metric_code_directions"])), float(t(a[1]["metric_code_directions"]))
        assert abs(float(t(a[0]["reg_isotropy_loss"])) - 0.3 * math.log(D0 / d0)) < 1e-4
        plain1 = float(t(a[1]["reg_isotropy_loss"]))
        _, b = run([1e6, None, None])
        assert abs(float(t(b[0]["reg_isotropy_loss"])) - 0.3 * math.log(1e6 / float(t(b[0]["metric_code_directions"])))) < 1e-3
        assert abs(float(t(b[1]["reg_isotropy_loss"])) - plain1) < 1e-5          # level 1 has no floor
        model, c = run([0.5, None, None])                                         # directions are never below 1
        reg = t(c[0]["reg_isotropy_loss"])
        assert float(reg) == 0.0
        params = [p for p in model.layers[0].compressor.parameters() if p.requires_grad]
        if reg.requires_grad:
            g = torch.autograd.grad(reg, params, allow_unused=True, retain_graph=True)
            assert all(x is None or float(x.abs().sum()) == 0.0 for x in g)
        assert d0 >= 1.0 and d1 >= 1.0
    finally:
        for k, v in keep.items():
            setattr(Config, k, v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
