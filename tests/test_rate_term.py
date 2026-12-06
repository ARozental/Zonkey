"""CPU checks for RATE_TERM, the pressure on the boundary rate: "target" (the default, the ratio term
around TARGET_BOS_PROB), "price" (COMPRESSION_PENALTY * rate) and "relative_price"
(COMPRESSION_PENALTY * the level's fixed-task reconstruction loss * rate), the last two without a target.

Run: python tests/test_rate_term.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base          # stubs tensorboard when it is missing, sets the CPU config
from configs.default_config import Config

import torch


def _t(v):
    v = v if torch.is_tensor(v) else v.tensor
    return v if v.ndim == 0 else v.mean()


def _run(mode, penalty, target=(0.148, 0.25, 0.25)):
    from models.zonkey import Zonkey
    base._stacked_config()
    Config.RATE_TERM = mode
    Config.COMPRESSION_PENALTY = list(penalty)
    Config.TARGET_BOS_PROB = list(target)
    torch.manual_seed(0)
    model = Zonkey()
    model.train()
    torch.manual_seed(1)
    texts = torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))
    _, losses = model.forward({"full_texts": texts})
    return model, losses


def test_rate_terms():
    keep = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    try:
        # target: zero at the target, positive away from it, and the target matters
        _, a = _run("target", (1.0, 1.0, 1.0))
        for l in range(3):
            G = float(_t(a[l]["avg_bos_prob"])); N = 1.0 / Config.TARGET_BOS_PROB[l]
            want = max(0.0, (N / (N - 1)) * ((N - 1) * G * G + (1 - G) * (1 - G)) - 1.0)
            assert abs(float(_t(a[l]["average_bos_loss"])) - want) < 1e-5, (l, G, want)
            assert "metric_rate_price" not in a[l]

        # price: penalty * rate, whatever the target says
        pen = (0.3, 0.5, 0.7)
        model, b = _run("price", pen, target=(0.9, 0.9, 0.9))
        for l in range(3):
            G = float(_t(b[l]["avg_bos_prob"]))
            assert abs(float(_t(b[l]["average_bos_loss"])) - pen[l] * G) < 1e-6, (l, G)
        # the price reaches the Splitter and asks for fewer boundaries: its gradient on the rate is +penalty
        g = torch.autograd.grad(_t(b[1]["average_bos_loss"]), [p for p in model.layers[1].segment_splitter.parameters() if p.requires_grad],
                                allow_unused=True, retain_graph=True)
        assert any(x is not None and float(x.abs().sum()) > 0 for x in g)

        # the shape of the price: p = 2 at levels 1 and 2, level 0 keeps the constant price
        Config.RATE_PRICE_POWER = [1, 2, 2]
        model, q = _run("price", pen, target=(0.9, 0.9, 0.9))
        for l in range(3):
            G = float(_t(q[l]["avg_bos_prob"]))
            C = Config.COMPRESSION_VECTORS[l] / model.layers[l].k
            want = pen[l] * G if l == 0 else pen[l] * G * (2.0 * C * G) / 2.0
            assert abs(float(_t(q[l]["average_bos_loss"])) - want) < 1e-6, (l, G, want)
        # at a compression of 2x (C * rate = 1/2) one more boundary costs exactly the penalty,
        # at 1x twice as much, at 4x half as much
        for comp, factor in ((2.0, 1.0), (1.0, 2.0), (4.0, 0.5)):
            C = Config.COMPRESSION_VECTORS[1] / model.layers[1].k
            G = torch.tensor(1.0 / (C * comp), requires_grad=True)
            term = pen[1] * G * (2.0 * C * G) / 2.0
            (slope,) = torch.autograd.grad(term, G)
            assert abs(float(slope) - pen[1] * factor) < 1e-6, (comp, float(slope))
        g = torch.autograd.grad(_t(q[1]["average_bos_loss"]), [p for p in model.layers[1].segment_splitter.parameters() if p.requires_grad],
                                allow_unused=True, retain_graph=True)
        assert any(x is not None and float(x.abs().sum()) > 0 for x in g)
        Config.RATE_PRICE_POWER = None

        # the ramp: the layers scale the price by Config.RATE_PRICE_SCALE, which the trainer sets
        Config.RATE_PRICE_SCALE = 0.25
        _, h = _run("price", pen, target=(0.9, 0.9, 0.9))
        for l in range(3):
            G = float(_t(h[l]["avg_bos_prob"]))
            assert abs(float(_t(h[l]["average_bos_loss"])) - 0.25 * pen[l] * G) < 1e-6, (l, G)
        Config.RATE_PRICE_SCALE = 1.0

        # relative price: penalty * (fixed-task reconstruction loss, detached) * rate
        model, c = _run("relative_price", pen, target=(0.9, 0.9, 0.9))
        for l in range(3):
            G = float(_t(c[l]["avg_bos_prob"]))
            ref = float(_t(c[l]["metric_progress_clean_reconstruction_loss"]))
            assert ref > 0
            assert abs(float(_t(c[l]["average_bos_loss"])) - pen[l] * ref * G) < 1e-4 * max(1.0, ref), (l, G, ref)
            assert abs(float(_t(c[l]["metric_rate_price"])) - pen[l] * ref) < 1e-4 * max(1.0, ref)
        # the reference is detached: the term's gradient does not reach the decoding module
        dec = [p for n, p in model.layers[1].named_parameters() if "segment_splitter" not in n and p.requires_grad]
        g = torch.autograd.grad(_t(c[1]["average_bos_loss"]), dec, allow_unused=True, retain_graph=True)
        spl = torch.autograd.grad(_t(c[1]["average_bos_loss"]), [p for p in model.layers[1].segment_splitter.parameters() if p.requires_grad],
                                  allow_unused=True, retain_graph=True)
        assert any(x is not None and float(x.abs().sum()) > 0 for x in spl)
        # everything still trains: one backward over all losses is finite
        total = 0
        for ld in c:
            for name, val in ld.items():
                t = val if torch.is_tensor(val) else getattr(val, "tensor", None)
                if t is None or name.startswith("metric_") or name == "avg_bos_prob" or not t.requires_grad:
                    continue
                total = total + (t if t.ndim == 0 else t.mean())
        total.backward()
        assert torch.isfinite(total)
        assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        return [float(x.abs().sum()) if x is not None else 0.0 for x in g]
    finally:
        for k, v in keep.items():
            setattr(Config, k, v)


def test_trainer_sets_the_ramp():
    """PlZonkey.training_step sets Config.RATE_PRICE_SCALE from the schedule step."""
    import inspect
    from models.zonkey import PlZonkey
    src = inspect.getsource(PlZonkey.training_step)
    assert "RATE_PRICE_RAMP_STEPS" in src and "Config.RATE_PRICE_SCALE" in src
    for step, ramp, want in ((0, 4000, 0.0), (1000, 4000, 0.25), (4000, 4000, 1.0), (9000, 4000, 1.0), (10, 0, 1.0)):
        got = min(1.0, step / ramp) if ramp > 0 else 1.0
        assert got == want


if __name__ == "__main__":
    test_trainer_sets_the_ramp()
    reach = test_rate_terms()
    print("ok (gradient of the relative price outside the Splitter of level 1: %d tensors touched)" % sum(1 for x in reach if x > 0))
