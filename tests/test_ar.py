"""CPU checks for the autoregressive next-child prediction (Config.AR_WEIGHT, off by default):
the denoiser reads a document's child codes left to right, predicts every child from the ones
before it and is scored against detached real codes; with AR_RECONSTRUCTION_WEIGHT the level below
decodes a sample of the predictions with a learned token in the time slot.

Run: python tests/test_ar.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base          # stubs tensorboard when it is missing, sets the CPU config
from configs.default_config import Config

import torch
import torch.nn.functional as F


def _t(v):
    v = v if torch.is_tensor(v) else v.tensor
    return v if v.ndim == 0 else v.mean()


def _ar_config(ar=(0.0, 1.0, 1.0), rec=(0.0, 0.25, 0.25)):
    base._stacked_config()
    Config.RATE_TERM = "price"
    Config.COMPRESSION_PENALTY = [0.5, 2.1, 2.1]
    Config.AR_WEIGHT = list(ar)
    Config.AR_RECONSTRUCTION_WEIGHT = list(rec)
    Config.AR_RANDOM_NEGATIVES = 16
    Config.AR_GUESS_NEGATIVES = 3
    Config.AR_GUESS_WEIGHT = 1.0


def _texts(seed=1):
    torch.manual_seed(seed)
    return torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))


def _keep():
    return {k: getattr(Config, k) for k in dir(Config) if k.isupper()}


def _restore(keep):
    for k, v in keep.items():
        setattr(Config, k, v)


def test_causal_attention_does_not_read_the_future():
    from models.transformer import TransformerEncoder
    keep = _keep()
    try:
        base._stacked_config()
        torch.manual_seed(0)
        enc = TransformerEncoder(d_model=32, n_heads=4, d_ff=64, max_seq_len=24, num_layers=2)
        x = torch.randn(3, 20, 32)
        exist = torch.ones(3, 20)
        exist[1, 15:] = 0.0                               # padding at the end of one row
        y = enc(x, exist, causal=True)
        x2 = x.clone()
        x2[:, 9] = torch.randn(3, 32)                     # (a constant added to every dim would vanish in the layer norms)
        y2 = enc(x2, exist, causal=True)
        assert torch.allclose(y[:, :9], y2[:, :9], atol=1e-6), "a position before 9 changed"
        assert not torch.allclose(y[:, 9:], y2[:, 9:], atol=1e-4), "positions from 9 on must change"
        assert torch.isfinite(y).all()
        # the ordinary (bidirectional) pass does read the future, and is unchanged by the new argument
        z, z2 = enc(x, exist), enc(x2, exist)
        assert not torch.allclose(z[:, :9], z2[:, :9], atol=1e-4)
        assert torch.equal(z, enc(x, exist, causal=False))
    finally:
        _restore(keep)


def test_guesses_are_regrouped_per_child():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _ar_config()
        torch.manual_seed(0)
        layer = Zonkey().layers[1]
        docs, T, G, D = 2, 5, 3, 8
        # six windows of two slots; (doc, position) per slot, -1 = no document position
        pos = torch.tensor([[[0, 0], [0, 1]], [[0, 1], [0, 2]], [[0, 1], [0, 9]],
                            [[1, 4], [1, -1]], [[0, 1], [1, 4]], [[0, 1], [1, 0]]])
        has = torch.tensor([[True, True], [True, False], [True, True], [True, True], [True, True], [True, False]])
        guess = torch.arange(6 * 2, dtype=torch.float32).view(6, 2, 1).repeat(1, 1, D) + 1.0
        guess[..., 0] = -guess[..., 0]                     # not all parallel
        codes, avail = layer._guesses_per_child(guess, has, pos, docs, T, G)
        assert codes.shape == (docs * T, G, D) and avail.shape == (docs * T, G)
        want = {0: 1, 1: 3, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 2}   # (0,1) was guessed 5 times: 3 kept
        assert {i: int(avail[i].sum()) for i in range(docs * T)} == want, avail.sum(-1)
        # the first guesses in window order are the ones kept, as unit vectors
        g = torch.nn.functional.normalize(guess.reshape(-1, D), dim=-1)
        assert torch.allclose(codes[0, 0], g[0]) and torch.allclose(codes[1, 0], g[1])
        assert torch.allclose(codes[1, 1], g[2]) and torch.allclose(codes[1, 2], g[4])
        assert torch.allclose(codes[9, 0], g[6]) and torch.allclose(codes[9, 1], g[9])
        assert float(codes[~avail].abs().sum()) == 0.0
    finally:
        _restore(keep)


def test_ar_losses_and_what_they_reach():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _ar_config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        assert model.layers[0].ar_time_token is not None and model.layers[1].ar_time_token is not None
        assert model.layers[2].ar_time_token is None and model.layers[0].ar_weight == 0.0
        # the denoiser's position table covers a whole document of children
        pos = model.layers[1].denoiser.layers[0].self_attn.pos
        table = pos.pe if hasattr(pos, "pe") else pos.cos_cached
        assert table.shape[0] >= Config.MAX_DOC_LENGTHS[1] + model.layers[1].prompt_len
        _, losses = model.forward({"full_texts": _texts()})
        assert not any(k.startswith("ar_") or k.startswith("metric_ar_") for k in losses[0])
        for l in (1, 2):
            for k in ("ar_loss", "ar_reconstruction_loss", "ar_existence_loss", "metric_ar_p", "metric_ar_top1",
                      "metric_ar_angle", "metric_ar_fixed_ce", "metric_ar_copy"):
                assert k in losses[l] and torch.isfinite(_t(losses[l][k])), (l, k)
            assert float(_t(losses[l]["ar_loss"])) > 0
            assert 0.0 <= float(_t(losses[l]["metric_ar_p"])) <= 1.0
        # the AR loss alone: reaches the denoiser of its level, not the decompressor, and the codes it reads
        lay = model.layers[1]
        g_den = torch.autograd.grad(_t(losses[1]["ar_loss"]), [p for p in lay.denoiser.parameters()], allow_unused=True, retain_graph=True)
        assert any(x is not None and float(x.abs().sum()) > 0 for x in g_den)
        g_dec = torch.autograd.grad(_t(losses[1]["ar_loss"]), [p for p in lay.decompressor.parameters()], allow_unused=True, retain_graph=True)
        assert all(x is None or float(x.abs().sum()) == 0 for x in g_dec)
        g_low = torch.autograd.grad(_t(losses[1]["ar_loss"]), [p for p in model.layers[0].compressor.parameters()], allow_unused=True, retain_graph=True)
        assert any(x is not None and float(x.abs().sum()) > 0 for x in g_low), "the context codes carry the gradient down"
        # the terms sit on top of the mean and outside loss/progress
        total, levels = aggregate_leveled_losses(losses)
        prog, prog_levels = aggregate_progress(losses)
        stripped = [{k: v for k, v in ld.items() if not k.startswith("ar_")} for ld in losses]
        total0, levels0 = aggregate_leveled_losses(stripped)
        prog0, _ = aggregate_progress(stripped)
        assert torch.allclose(prog, prog0), "loss/progress must not see the AR terms"
        for l in (1, 2):
            n = sum(1 for k, v in stripped[l].items() if not k.startswith("metric_") and k != "avg_bos_prob" and (torch.is_tensor(v) or hasattr(v, "tensor")))
            extra = sum(_t(losses[l][k]) for k in ("ar_loss", "ar_reconstruction_loss", "ar_existence_loss"))
            assert torch.allclose(levels[l], levels0[l] + extra / n, rtol=1e-5, atol=1e-6), (l, n)
        assert torch.allclose(levels[0], levels0[0])
        # everything together backpropagates to finite gradients
        total.backward()
        assert torch.isfinite(total)
        assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    finally:
        _restore(keep)


def test_ar_prediction_of_a_child_reads_only_the_children_before_it():
    """Changing child j of a document leaves the predictions of children 0..j untouched."""
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _ar_config(rec=(0.0, 0.0, 0.0))
        torch.manual_seed(0)
        lay = Zonkey().layers[1]
        lay.eval()
        docs, T, D = 3, Config.MAX_DOC_LENGTHS[1], Config.D_MODEL[1]
        torch.manual_seed(2)
        seq = torch.randn(docs, T, D)
        real = torch.ones(docs, T, dtype=torch.bool)
        real[2, 30:] = False
        seq[2, 30:] = 0.0

        def predict(s):
            children = lay.norm_tokens(s)
            prefix = lay._mlm_denoiser_prefix(docs, children.dtype)
            P = prefix.shape[1]
            x = torch.cat([prefix, children], dim=1)
            ex = torch.cat([torch.ones(docs, P), real.float()], dim=1)
            return lay.norm_tokens(lay.denoiser(x, ex, causal=True)[:, P - 1:P - 1 + T])

        with torch.no_grad():
            a = predict(seq)
            seq2 = seq.clone()
            seq2[:, 7] = torch.randn(docs, D)
            b = predict(seq2)
        assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5), "the prediction of child <= 7 read child 7"
        assert not torch.allclose(a[:, 8:20], b[:, 8:20], atol=1e-3)
    finally:
        _restore(keep)


def test_off_by_default_changes_nothing():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        base._stacked_config()
        Config.RATE_TERM = "price"
        Config.COMPRESSION_PENALTY = [0.5, 2.1, 2.1]
        assert list(Config.AR_WEIGHT) == [0.0, 0.0, 0.0] and list(Config.AR_RECONSTRUCTION_WEIGHT) == [0.0, 0.0, 0.0]
        torch.manual_seed(0)
        off = Zonkey()
        names_off = [n for n, _ in off.named_parameters()]
        assert not any("ar_time_token" in n for n in names_off)
        off.train()
        torch.manual_seed(3)
        _, losses = off.forward({"full_texts": _texts()})
        assert not any(k.startswith("ar_") or k.startswith("metric_ar_") for ld in losses for k in ld)
        # with AR on: the same weights plus one vector per level that decodes AR codes
        _ar_config()
        torch.manual_seed(0)
        on = Zonkey()
        names_on = [n for n, _ in on.named_parameters()]
        added = sorted(set(names_on) - set(names_off))
        assert added == ["layers.0.ar_time_token", "layers.1.ar_time_token"], added
        assert not set(names_off) - set(names_on)
        n_off = sum(p.numel() for p in off.parameters())
        n_on = sum(p.numel() for p in on.parameters())
        assert n_on - n_off == Config.D_MODEL[0] + Config.D_MODEL[1]
    finally:
        _restore(keep)


def test_from_ar_token_is_an_offset():
    """The 'from AR' vector is added to the t=0 time embedding: at zero (its start) the decode is
    the ordinary clean decode, and a non-zero vector changes it."""
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _ar_config()
        torch.manual_seed(0)
        model = Zonkey()
        model.eval()
        with torch.no_grad():
            for lower in (model.layers[0], model.layers[1]):
                cv, d = Config.COMPRESSION_VECTORS[lower.level], Config.D_MODEL[lower.level]
                code = F.normalize(torch.randn(3, cv * d), dim=-1).view(3, cv, d) * lower.upwards_norm
                t0 = torch.zeros(3)
                plain, plain_real = lower.compressed_to_denoised(code, t0, self_cond=None)
                assert float(lower.ar_time_token.abs().sum()) == 0.0
                same, same_real = lower.compressed_to_denoised(code, t0, self_cond=None, time_token=lower.ar_time_token)
                assert torch.allclose(plain, same, atol=1e-6) and torch.allclose(plain_real, same_real, atol=1e-6)
                moved, _ = lower.compressed_to_denoised(code, t0, self_cond=None, time_token=torch.randn(d))
                assert not torch.allclose(plain, moved, atol=1e-4)
    finally:
        _restore(keep)


def test_ar_ramp():
    """Config.AR_SCALE (set by the trainer from AR_RAMP_START / AR_RAMP_STEPS) scales every AR term;
    the unweighted AR loss stays logged."""
    import inspect
    from models.zonkey import Zonkey, PlZonkey, aggregate_leveled_losses
    src = inspect.getsource(PlZonkey.training_step)
    assert "AR_RAMP_START" in src and "AR_RAMP_STEPS" in src and "Config.AR_SCALE" in src
    for step, start, ramp, want in ((0, 2000, 2000, 0.0), (2000, 2000, 2000, 0.0), (2500, 2000, 2000, 0.25),
                                    (4000, 2000, 2000, 1.0), (9000, 2000, 2000, 1.0), (5, 0, 0, 1.0), (5, 10, 0, 0.0)):
        got = (min(1.0, max(0.0, (step - start) / ramp)) if ramp > 0 else (1.0 if step >= start else 0.0))
        assert got == want, (step, start, ramp, got)
    keep = _keep()
    try:
        _ar_config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        seen = {}
        for scale in (1.0, 0.25, 0.0):
            Config.AR_SCALE = scale
            for layer in model.layers:
                layer._pending_clean_for_queue = None
                layer._pending_ids_for_queue = None
            torch.manual_seed(5)
            _, losses = model.forward({"full_texts": _texts(31)})
            seen[scale] = {l: (float(_t(losses[l]["ar_loss"])), float(_t(losses[l]["metric_ar_loss_unweighted"])),
                               float(_t(losses[l]["metric_ar_scale"]))) for l in (1, 2)}
            if scale == 0.0:
                total, _ = aggregate_leveled_losses(losses)
                model.zero_grad(set_to_none=True)
                total.backward()
                assert torch.isfinite(total)
                assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        for l in (1, 2):
            full, raw, sc = seen[1.0][l]
            assert full > 0 and abs(sc - 1.0) < 1e-6
            assert abs(seen[0.25][l][0] - 0.25 * full) < 1e-4 * max(1.0, full), (l, seen[0.25][l], full)
            assert abs(seen[0.25][l][1] - raw) < 1e-4 * max(1.0, raw), "the unweighted loss does not depend on the scale"
            assert seen[0.0][l][0] == 0.0 and abs(seen[0.0][l][1] - raw) < 1e-4 * max(1.0, raw)
    finally:
        _restore(keep)


def test_trainer_steps_with_ar():
    from models.zonkey import PlZonkey, aggregate_leveled_losses
    keep = _keep()
    try:
        _ar_config()
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.MUON_NEURON_NORM = True
        torch.manual_seed(0)
        pl = PlZonkey()
        opt = pl.configure_optimizers()["optimizer"]
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        assert id(pl.model.layers[0].ar_time_token) in in_opt and id(pl.model.layers[1].ar_time_token) in in_opt
        model = pl.model
        model.train()
        before = model.layers[1].ar_time_token.detach().clone()
        seen = []
        for step in range(4):
            _, losses = model.forward({"full_texts": _texts(20 + step)})
            total, _ = aggregate_leveled_losses(losses)
            assert torch.isfinite(total)
            seen.append(float(_t(losses[1]["ar_loss"])))
            total.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            for layer in model.layers:
                layer.push_clean_to_queue()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        return seen, float((model.layers[1].ar_time_token.detach() - before).abs().sum())
    finally:
        _restore(keep)


def test_ar_generation_and_sample_print():
    """ZonkeyLayer.ar_generate continues a sequence of child codes with the AR pass; the trainer's
    sample print calls it for every level that has the pass."""
    import contextlib
    import io
    from models.zonkey import PlZonkey
    keep = _keep()
    try:
        _ar_config()
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.PRINT_EVERY_N_STEPS = 5
        torch.manual_seed(0)
        pl = PlZonkey()
        model = pl.model
        model.train()
        batch = {"full_texts": _texts(4)}
        with torch.no_grad():
            leveled, _ = model.forward(batch)
        for layer in model.layers:
            layer._pending_clean_for_queue = None
            layer._pending_ids_for_queue = None
        for N in (1, 2):
            layer = model.layers[N]
            kids = leveled[N - 1][0]
            D = Config.D_MODEL[N]
            a = layer.ar_generate(5, prompt=kids[:3])
            assert a.shape == (5, D) and torch.isfinite(a).all()
            assert torch.equal(a, layer.ar_generate(5, prompt=kids[:3])), "no sampling noise: the same prompt gives the same children"
            assert torch.allclose(a.norm(dim=-1), layer.norm_tokens(kids[:1].unsqueeze(0)).norm(dim=-1).reshape(1).expand(5), rtol=1e-4)
            assert layer.ar_generate(4, prompt=None).shape == (4, D)
            raw = layer.ar_generate(5, prompt=kids[:3], feedback="raw")
            assert raw.shape == (5, D) and not torch.allclose(raw, a, atol=1e-4)
            other = layer.ar_generate(1, prompt=kids[1:4])
            assert not torch.allclose(other[0], a[0], atol=1e-5), "the prediction must depend on the prompt"
            assert layer.ar_generate(10 ** 6, prompt=kids[:3]).shape[0] == Config.MAX_DOC_LENGTHS[N] - 3
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                doc = model.ar_generate_sequence_from_level_N(N, num_children=6, prompt=kids[:3])
                again = model.ar_generate_sequence_from_level_N(N, num_children=0, prompt=kids[:3])
            assert doc is not None and doc.shape[-1] == Config.D_MODEL[0] and torch.isfinite(doc).all()
            assert again is not None and out.getvalue().count("\n") == 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pl._print_samples(batch, 5)
        text = out.getvalue()
        for N in (1, 2):
            for part in ("the prompt", "the real text after it", "the AR continuation of the prompt", "from the start of a document"):
                assert f"AR level {N}: {part}" in text, (N, part)
        assert "the sample print failed" not in text, text[-3000:]
        # the print leaves nothing behind for the next training step
        assert all(layer._pending_clean_for_queue is None for layer in model.layers)
    finally:
        _restore(keep)


if __name__ == "__main__":
    test_causal_attention_does_not_read_the_future()
    test_guesses_are_regrouped_per_child()
    test_ar_prediction_of_a_child_reads_only_the_children_before_it()
    test_off_by_default_changes_nothing()
    test_ar_losses_and_what_they_reach()
    test_ar_ramp()
    test_from_ar_token_is_an_offset()
    test_ar_generation_and_sample_print()
    seen, moved = test_trainer_steps_with_ar()
    print("ok (level-1 AR loss over 4 steps: %s; the level-1 'from AR' token moved by %.2e)" % (", ".join("%.3f" % v for v in seen), moved))
