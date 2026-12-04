"""CPU checks for the encoder Decompressor (Config.DECOMPRESSOR_ENCODER), the existence read again
after every Denoiser layer (Config.EXISTENCE_PER_LAYER, EXISTS_LAYER_WEIGHT) and, with both on,
the AR pass and ONE_LEVEL_GRADIENTS. All off by default.

Run: python tests/test_encoder_decompressor.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base          # stubs tensorboard when it is missing, sets the CPU config
import test_ar as ar
from configs.default_config import Config

import torch

_t, _texts, _keep, _restore = ar._t, ar._texts, ar._keep, ar._restore


def _old_config():
    """The AR run's settings at toy size, with the three switches off."""
    ar._ar_config()
    Config.NUM_UPWARD_LAYERS = [2, 2, 2]
    Config.NUM_DENOISER_LAYERS = [3, 3, 2]
    Config.USE_GRADIENT_CHECKPOINTING = True
    Config.DECOMPRESSOR_ENCODER = False
    Config.EXISTENCE_PER_LAYER = False
    Config.EXISTS_LAYER_WEIGHT = None
    Config.ONE_LEVEL_GRADIENTS = False


def _new_config(layer_weight=1.0, one_level=True):
    _old_config()
    Config.DECOMPRESSOR_ENCODER = True
    Config.EXISTENCE_PER_LAYER = True
    Config.EXISTS_LAYER_WEIGHT = [layer_weight] * 3
    Config.ONE_LEVEL_GRADIENTS = one_level


def test_isolated_prefix():
    from models.transformer import TransformerEncoder
    keep = _keep()
    try:
        base._stacked_config()
        Config.USE_GRADIENT_CHECKPOINTING = True
        torch.manual_seed(0)
        enc = TransformerEncoder(d_model=32, n_heads=4, d_ff=64, max_seq_len=24, num_layers=2)
        P, S = 5, 16
        x = torch.randn(3, S, 32)
        with torch.no_grad():
            y = enc(x, None, isolated_prefix=P)
            x2 = x.clone(); x2[:, 11] = torch.randn(3, 32)            # a position after the prefix
            y2 = enc(x2, None, isolated_prefix=P)
            assert torch.equal(y[:, :P], y2[:, :P]), "the prefix must not read what follows it"
            assert not torch.allclose(y[:, P:11], y2[:, P:11], atol=1e-4), "earlier queries read later ones"
            assert not torch.allclose(y[:, 12:], y2[:, 12:], atol=1e-4), "later queries read earlier ones"
            x3 = x.clone(); x3[:, 2] = torch.randn(3, 32)             # a prefix position
            y3 = enc(x3, None, isolated_prefix=P)
            assert not torch.allclose(y[:, P:], y3[:, P:], atol=1e-4), "every query reads the prefix"
            assert not torch.allclose(y[:, :P], y3[:, :P], atol=1e-4), "the prefix reads itself"
            # with existence: the same wall on top of the probabilistic scaling
            exist = torch.ones(3, S); exist[:, 12:] = 0.3
            e1, e2 = enc(x, exist, isolated_prefix=P), enc(x2, exist, isolated_prefix=P)
            assert torch.equal(e1[:, :P], e2[:, :P]) and not torch.allclose(e1[:, P:], e2[:, P:], atol=1e-4)
            # queries apart: a query reads the prefix and itself, no other query
            a1, a2 = enc.layers[0].encode(x, None, isolated_prefix=P, queries_apart=True)[1], enc.layers[0].encode(x2, None, isolated_prefix=P, queries_apart=True)[1]
            others = [i for i in range(S) if i != 11]
            assert torch.equal(a1[:, others], a2[:, others]) and not torch.allclose(a1[:, 11], a2[:, 11], atol=1e-4)
            a3 = enc.layers[0].encode(x3, None, isolated_prefix=P, queries_apart=True)[1]
            assert not torch.allclose(a1[:, P:], a3[:, P:], atol=1e-4), "every query still reads the prefix"
            assert torch.isfinite(enc(x, None, isolated_prefix=P, queries_apart=True)).all()
            # the argument's default changes nothing
            assert torch.equal(enc(x, exist), enc(x, exist, isolated_prefix=0))
            assert not torch.allclose(enc(x, exist)[:, :P], enc(x2, exist)[:, :P], atol=1e-4)
        # per-layer checkpointing with no existence, and gradients through the wall
        xg = x.clone().requires_grad_(True)
        out = enc(xg, None, isolated_prefix=P)
        out[:, :P].sum().backward()
        assert float(xg.grad[:, P:].abs().sum()) == 0.0 and float(xg.grad[:, :P].abs().sum()) > 0
        assert all(p.grad is not None for p in enc.layers[0].self_attn.W_qkv.parameters())
    finally:
        _restore(keep)


def test_off_by_default():
    from models.zonkey import Zonkey
    from models.transformer import DecoderAttention
    keep = _keep()
    try:
        _old_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        for lay in model.layers:
            assert isinstance(lay.decompressor.layers[0].self_attn, DecoderAttention)
            assert not lay.decompressor_encoder and not lay.existence_per_layer
        _, losses = model.forward({"full_texts": _texts()})
        for l in range(3):
            assert not any(k.startswith("layer_") or "draft_existence" in k for k in losses[l]), sorted(losses[l])
        out = model.layers[1].compressed_to_denoised(torch.randn(4, 2, 128), 0.0)
        assert len(out) == 2
        out = model.layers[1].compressed_to_denoised(torch.randn(4, 2, 128), 0.0, return_layer_existence=True)
        assert len(out) == 3 and out[2] is None
    finally:
        _restore(keep)


def test_the_encoder_draft():
    from models.zonkey import Zonkey
    from models.transformer import ProbabilisticAttention, DecoderAttention
    keep = _keep()
    try:
        def draft_and_prompt(model, lvl, codes):
            lay = model.layers[lvl]
            seen = {}
            orig = lay.denoiser.forward
            def spy(x, *a, **k):
                seen["x"] = x.detach().clone()
                return orig(x, *a, **k)
            lay.denoiser.forward = spy
            with torch.no_grad():
                lay.compressed_to_denoised(codes, 0.0)
            lay.denoiser.forward = orig
            P = lay.prompt_len
            return seen["x"][:, P:], seen["x"][:, :P]

        for encoder in (True, False):
            _new_config() if encoder else _old_config()
            torch.manual_seed(0)
            model = Zonkey(); model.train()
            for lvl in range(3):
                lay = model.layers[lvl]
                attn = lay.decompressor.layers[0].self_attn
                assert isinstance(attn, ProbabilisticAttention if encoder else DecoderAttention)
                torch.manual_seed(1)
                codes = lay.norm_tokens(torch.randn(5, Config.COMPRESSION_VECTORS[lvl], Config.D_MODEL[lvl]))
                draft, prompt = draft_and_prompt(model, lvl, codes)
                # the Denoiser gets the prompt itself, not the Decompressor's rewrite of it
                assert torch.equal(prompt[:, 2:], codes)
                # the draft follows the code
                draft_b, _ = draft_and_prompt(model, lvl, lay.norm_tokens(torch.randn_like(codes)))
                assert not torch.allclose(draft, draft_b, atol=1e-3)
                # a query reads the queries after it only in the encoder
                with torch.no_grad():
                    saved = lay.draft_queries[0, -1].clone()
                    lay.draft_queries[0, -1] = torch.randn_like(saved)
                    draft_c, _ = draft_and_prompt(model, lvl, codes)
                    lay.draft_queries[0, -1] = saved
                changed = not torch.allclose(draft[:, 0], draft_c[:, 0], atol=1e-5)
                assert changed == encoder, (lvl, encoder)
    finally:
        _restore(keep)


def test_existence_is_read_again_after_every_layer():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        for lvl in range(3):
            lay = model.layers[lvl]
            P, n = lay.prompt_len, len(lay.denoiser.layers)
            used, hooks, seen = [], [], {}
            for tl in lay.denoiser.layers:
                hooks.append(tl.self_attn.register_forward_pre_hook(
                    lambda mod, args, kwargs: used.append(kwargs["existence_probs"].detach().clone()), with_kwargs=True))
            last = lay.denoiser.layers[-1]
            orig_encode = last.encode
            def spy_encode(x, *a, **k):
                ep, y = orig_encode(x, *a, **k)
                seen["last"] = y
                return ep, y
            last.encode = spy_encode
            orig_fwd = lay.denoiser.forward
            def spy_fwd(x, *a, **k):
                seen["x"] = x
                return orig_fwd(x, *a, **k)
            lay.denoiser.forward = spy_fwd
            torch.manual_seed(2)
            codes = lay.norm_tokens(torch.randn(6, Config.COMPRESSION_VECTORS[lvl], Config.D_MODEL[lvl])).requires_grad_(True)
            denoised, real, between = lay.compressed_to_denoised(codes, 0.0, return_layer_existence=True)
            assert len(used) == n and len(between) == n, (lvl, len(used), len(between))
            for i in range(n):
                assert torch.equal(used[i][:, :P], torch.ones_like(used[i][:, :P])), "the prompt always exists"
                assert torch.equal(used[i][:, P:], between[i].detach()), (lvl, i)
            assert all(not torch.allclose(between[i], between[i + 1], atol=1e-6) for i in range(n - 1)), "the estimate must change"
            # one formula for every read: on the last layer's output it gives the returned estimate
            again = lay._existence_after_layer(seen["last"], seen["x"][:, P:])
            assert torch.allclose(again, real, atol=1e-6)
            # the estimates between the layers pass gradient to the head, the draft and the layers before them
            g = torch.autograd.grad(between[-1].sum(), [lay.bos_layer.weight, lay.draft_queries,
                                                         lay.denoiser.layers[0].self_attn.W_qkv.weight, codes],
                                    retain_graph=True, allow_unused=True)
            assert all(x is not None and float(x.abs().sum()) > 0 for x in g), lvl
            (denoised.sum() + real.sum()).backward()              # per-layer checkpointing recomputes the reads
            for h in hooks:
                h.remove()
            # the passes whose existence is data keep it: nothing is read between the layers
            used.clear()
            hooks = [tl.self_attn.register_forward_pre_hook(
                lambda mod, args, kwargs: used.append(kwargs["existence_probs"].detach().clone()), with_kwargs=True)
                for tl in lay.denoiser.layers]
            x = torch.randn(4, P + 6, Config.D_MODEL[lvl]); exist = torch.ones(4, P + 6); exist[:, P + 3:] = 0.25
            with torch.no_grad():
                out = lay.denoiser(x, exist)
                lay.denoiser(x, exist, causal=True)
            assert torch.is_tensor(out) and len(used) == 2 * n and all(torch.equal(u, exist) for u in used)
            for h in hooks:
                h.remove()
            last.encode, lay.denoiser.forward = orig_encode, orig_fwd
    finally:
        _restore(keep)


def test_the_loss_of_the_estimates_between_the_layers():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        _, losses = model.forward({"full_texts": _texts()})
        names = ("layer_clean_bos_loss", "layer_dirty_bos_loss")
        for l in range(3):
            for k in names + ("metric_draft_existence_mae", "metric_layer_existence_mae",
                              "metric_draft_length_error", "metric_clean_length_error"):
                assert k in losses[l] and torch.isfinite(_t(losses[l][k])), (l, k)
            assert all(float(_t(losses[l][k])) > -1e-6 for k in names), l
        # loss/progress does not see the new terms; the trained total gets each at the weight of one term
        stripped = [{k: v for k, v in d.items() if not k.startswith("layer_")} for d in losses]
        p_all, p_levels = aggregate_progress(losses)
        q_all, q_levels = aggregate_progress(stripped)
        assert torch.equal(p_all, q_all) and all(torch.equal(a, b) for a, b in zip(p_levels, q_levels))
        t_levels, s_levels = aggregate_leveled_losses(losses)[1], aggregate_leveled_losses(stripped)[1]
        for l in range(3):
            n_terms = sum(1 for k in stripped[l] if not k.startswith(("metric_", "ar_")) and k != "avg_bos_prob")
            extra = sum(_t(losses[l][k]) for k in losses[l] if k.startswith("layer_"))
            assert torch.allclose(t_levels[l], s_levels[l] + extra / n_terms, atol=1e-6), l
        # what the term trains: the head, the Decompressor (the draft's estimate) and the Denoiser
        lay = model.layers[1]
        term = _t(losses[1]["layer_clean_bos_loss"])
        for group in ([lay.bos_layer.weight], list(lay.decompressor.parameters()), list(lay.denoiser.layers[0].parameters())):
            g = torch.autograd.grad(term, group, allow_unused=True, retain_graph=True)
            assert any(x is not None and float(x.abs().sum()) > 0 for x in g)
        # weight 0: the estimates are still read and measured, without a loss of their own
        _new_config(layer_weight=0.0)
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        _, losses0 = model.forward({"full_texts": _texts()})
        for l in range(3):
            assert not any(k.startswith("layer_") for k in losses0[l]) and "metric_layer_existence_mae" in losses0[l]
    finally:
        _restore(keep)


def test_level_2_does_not_reach_level_0():
    import random
    from models.zonkey import Zonkey, aggregate_leveled_losses
    keep = _keep()
    try:
        _new_config(one_level=True)
        torch.manual_seed(7)
        model = Zonkey(); model.train()
        level_of = {}                                   # a layer's parameters include the levels below it
        for lvl in range(3):
            for p in model.layers[lvl].parameters():
                level_of.setdefault(id(p), lvl)
        params = [p for p in model.parameters() if id(p) in level_of]

        def grads(levels, one_level):
            Config.ONE_LEVEL_GRADIENTS = one_level
            model.zero_grad(set_to_none=True)
            torch.manual_seed(8); random.seed(8)
            _, losses = model.forward({"full_texts": _texts(3)})
            totals = aggregate_leveled_losses(losses)[1]          # with the AR and the layer terms
            sum(totals[l] for l in levels).backward()
            size = [0.0, 0.0, 0.0]
            for p in params:
                if p.grad is not None:
                    size[level_of[id(p)]] += float(p.grad.norm())
            return size

        top = grads([2], True)
        assert top[0] == 0.0 and top[1] > 0 and top[2] > 0, top
        mid = grads([1], True)
        assert mid[0] > 0 and mid[1] > 0, mid                      # a level still trains the one below it
        everything = grads([2], False)
        assert everything[0] > 0, "without the switch level 2 does reach level 0"
    finally:
        _restore(keep)


def test_a_checkpoint_of_the_decoder_layer_loads():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _old_config()
        torch.manual_seed(0)
        old = Zonkey().state_dict()
        _new_config()
        torch.manual_seed(1)
        model = Zonkey()
        own = model.state_dict()
        # run_trainer's weights-only rule: what matches in name and shape is loaded
        loadable = {k: v for k, v in old.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        assert len(loadable) == len(old), sorted(set(old) - set(loadable))[:5]
        new_keys = sorted(set(own) - set(old))
        assert new_keys and all(".decompressor.layers." in k and ".self_attn.gate_proj." in k for k in new_keys), new_keys
        res = model.load_state_dict(loadable, strict=False)
        assert sorted(res.missing_keys) == new_keys and not res.unexpected_keys
        for lvl in range(3):
            w = model.layers[lvl].decompressor.layers[0].self_attn.W_qkv.weight
            assert torch.equal(w, old["layers.%d.decompressor.layers.0.self_attn.W_qkv.weight" % lvl])
        # the gate the decoder layer did not have starts open; a gate of a layer that was not loaded stays random
        from models.transformer import open_new_attention_gates
        den_gate = model.layers[1].denoiser.layers[0].self_attn.gate_proj
        den_before = den_gate.weight.detach().clone()
        n = open_new_attention_gates(model, res.missing_keys, loadable.keys())
        assert n == len(new_keys)
        for lvl in range(3):
            attn = model.layers[lvl].decompressor.layers[0].self_attn
            assert float(attn.gate_proj.weight.abs().sum()) == 0.0 and torch.all(attn.gate_proj.bias == 6.0)
            x = torch.randn(2, 5, Config.D_MODEL[lvl])
            assert float(torch.sigmoid(attn.gate_proj(x)).min()) > 0.99
        assert torch.equal(den_gate.weight, den_before)
        fresh = [k for k in own if ".denoiser.layers.0.self_attn.gate_proj." in k]
        assert open_new_attention_gates(model, fresh, [k for k in loadable if ".denoiser." not in k]) == 0
        assert torch.equal(den_gate.weight, den_before)
    finally:
        _restore(keep)


def test_the_ar_pass_and_generation_are_unchanged_in_kind():
    keep = _keep()
    old = ar._ar_config
    try:
        def cfg(*a, **k):
            old(*a, **k)
            Config.DECOMPRESSOR_ENCODER = True
            Config.EXISTENCE_PER_LAYER = True
            Config.EXISTS_LAYER_WEIGHT = [1.0, 1.0, 1.0]
            Config.ONE_LEVEL_GRADIENTS = True
        ar._ar_config = cfg
        ar.test_ar_prediction_of_a_child_reads_only_the_children_before_it()
        ar.test_ar_generation_and_sample_print()
    finally:
        ar._ar_config = old
        _restore(keep)


def test_max_bos_prob():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        lay = model.layers[1]
        x = torch.randn(3, 10, Config.D_MODEL[1])
        cls_bias, head_bias = lay.segment_splitter.bos_classifier.bias, lay.bos_layer.bias
        saved = cls_bias.detach().clone(), head_bias.detach().clone()
        with torch.no_grad():                                    # saturated logits at every position
            cls_bias.fill_(1e3); head_bias.fill_(1e5)
        Config.MAX_BOS_PROB = None
        s_off, h_off = lay.segment_splitter.bos_classifier(x), lay.compute_bos_probability(x)
        Config.MAX_BOS_PROB = 0.99
        s_on, h_on = lay.segment_splitter.bos_classifier(x), lay.compute_bos_probability(x)
        assert float(s_off.max()) > 0.999 and float(h_off.max()) > 0.999, "the test needs saturated logits"
        assert float(s_on.max()) <= 0.99 + 1e-6 and float(h_on.max()) <= 0.99 + 1e-6
        assert torch.allclose(s_on, (s_off - Config.EPS) / (1 - Config.EPS) * (0.99 - Config.EPS) + Config.EPS, atol=1e-6)
        assert torch.allclose(h_on, h_off * 0.99)
        with torch.no_grad():
            cls_bias.copy_(saved[0]); head_bias.copy_(saved[1])
        _, losses = model.forward({"full_texts": _texts()})
        for l in range(3):
            assert float(_t(losses[l]["avg_bos_prob"])) <= 0.99
    finally:
        _restore(keep)


def test_padding_label_is_reachable():
    """Past the text the existence label stops the window as hard as the capped boundary head can:
    with MAX_BOS_PROB 0.99 the first position past the text keeps 0.01 of the existence before it
    (the head's floor), not 1e-6. On the text the label is unchanged; the Compressor's existence
    (the raw window probabilities) is untouched; off, the very same tensor comes back."""
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _new_config()
        Config.MISSED_BOUNDARY = 0.0
        torch.manual_seed(0)
        model = Zonkey()
        lay = model.layers[1]
        sp = lay.segment_splitter
        L = 16
        probs = torch.full((1, L), 1e-4)
        probs[0, [0, 5]] = 0.99 - 1e-3                      # a window start and one boundary on the text
        real = torch.zeros(1, L)
        real[0, :10] = 1                                    # the text ends after position 9
        probs = torch.where(real > 0.5, probs, torch.full_like(probs, 1 - 1e-6))   # as the Splitter lays them out
        Config.MAX_BOS_PROB = None
        assert sp.missed_boundary_probs(probs, real) is probs
        Config.MAX_BOS_PROB = 0.99
        label_p = sp.missed_boundary_probs(probs, real)
        assert torch.equal(label_p[0, :10], probs[0, :10])              # on the text: unchanged
        assert float(label_p[0, 10:].max()) <= 0.99 + 1e-7              # past it: at most the head's cap
        label = lay.bos_probs_to_inferred_real_position(label_p)[0]
        ratio = float(label[10] / label[9])
        assert abs(ratio - 0.01) < 1e-4, ratio                         # one capped stop: 1 - 0.99
        # the head saturated everywhere reaches exactly that: 1 - 0.99 per position
        x = torch.randn(1, L, Config.D_MODEL[1])
        with torch.no_grad():
            saved = lay.bos_layer.bias.detach().clone()
            lay.bos_layer.bias.fill_(1e5)
            head = lay.bos_probs_to_inferred_real_position(lay.compute_bos_probability(x))[0]
            lay.bos_layer.bias.copy_(saved)
        assert abs(float(head[1] / head[0]) - 0.01) < 1e-4
        # a whole forward pass runs, and the word metric comes with its admitted share
        _, losses = model.forward({"full_texts": _texts()})
        for l in range(3):
            for k, v in losses[l].items():
                if k.startswith("metric_") and "word" in k:
                    assert 0.0 <= float(_t(v)) <= 1.0, (l, k)
            if "metric_child_word_acc" in losses[l]:
                assert "metric_child_word_admitted" in losses[l]
    finally:
        _restore(keep)


def test_bos_logit_band():
    """Config.BOS_LOGIT_BAND: off, the Splitter's probabilities are the old ones bit for bit and no
    term is added; on, the penalty is zero inside the band and quadratic outside, only on decided
    positions, its gradient points back into the band, and loss/progress does not change."""
    import math
    from models.zonkey import Zonkey, aggregate_progress, aggregate_leveled_losses
    from splitter.segment_splitter import bos_logit_band_penalty
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        clf = model.layers[1].segment_splitter.bos_classifier
        x = torch.randn(3, 10, Config.D_MODEL[1])
        for top in (None, 0.99):
            Config.MAX_BOS_PROB = top
            assert torch.equal(clf(x), clf.probs(clf.logits(x)))
        Config.BOS_LOGIT_BAND = None
        assert bos_logit_band_penalty(torch.zeros(1, 4), torch.ones(1, 4, dtype=torch.bool)) is None
        Config.BOS_LOGIT_BAND = [0.001, 0.99]
        Config.BOS_LOGIT_REG_WEIGHT = [0.002, 0.02]
        lo, hi = math.log(0.001 / 0.999), math.log(0.99 / 0.01)
        z = torch.tensor([[0.0, hi + 1.0, lo - 2.0, hi + 50.0, lo + 0.5]], requires_grad=True)
        decided = torch.tensor([[True, True, True, False, True]])
        Config.BOS_LOGIT_REG_DELTA = 1.0
        pen, above, below, d_above, d_below = bos_logit_band_penalty(z, decided)
        # above: e = 1, within d: 0.02 * 1^2; below: e = 2, beyond d: 0.002 * 1 * (2 * 2 - 1)
        assert abs(float(pen) - (0.02 * 1.0 + 0.002 * 3.0) / 4) < 1e-6, float(pen)
        assert abs(float(above) - 0.25) < 1e-6 and abs(float(below) - 0.25) < 1e-6
        assert abs(float(d_above) - 1.0) < 1e-5 and abs(float(d_below) - 2.0) < 1e-5
        pen.backward()
        g = z.grad[0]
        assert g[0] == 0 and g[3] == 0 and g[4] == 0, g      # inside the band, or not decided
        assert abs(float(g[1]) - 2 * 0.02 * 1.0 / 4) < 1e-6   # 2 w e near the edge
        assert abs(float(g[2]) + 2 * 0.002 * 1.0 / 4) < 1e-6  # capped at 2 w d far out
        texts = _texts(3)
        out = {}
        for band in (None, [0.001, 0.99]):
            Config.BOS_LOGIT_BAND = band
            torch.manual_seed(7)
            _, losses = model.forward({"full_texts": texts})
            out[band is None] = (float(aggregate_progress(losses)[0]), float(aggregate_leveled_losses(losses)[0]), losses)
        assert out[True][0] == out[False][0], (out[True][0], out[False][0])
        assert out[False][1] >= out[True][1]
        for l in range(3):
            assert "reg_bos_logit_loss" not in out[True][2][l]
            reg = float(_t(out[False][2][l]["reg_bos_logit_loss"]))
            assert reg >= 0 and math.isfinite(reg), (l, reg)
            for k in ("metric_bos_logit_above_band", "metric_bos_logit_below_band"):
                assert float(_t(out[False][2][l][k + "_depth"])) >= 0.0
                assert 0.0 <= float(_t(out[False][2][l][k])) <= 1.0
    finally:
        _restore(keep)


def test_band_gradient_stays_in_the_classifier():
    """The band's penalty trains the Splitter's classifier only: no gradient reaches the input (the
    codes below, or level 0's embeddings), every classifier weight it moves gets the gradient it
    gets from the attached logits, and its value is the attached logits' value."""
    from models.zonkey import Zonkey
    from splitter.segment_splitter import bos_logit_band_penalty
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        Config.BOS_LOGIT_BAND = [0.4, 0.6]       # narrow: most positions fall outside
        Config.BOS_LOGIT_REG_WEIGHT = [0.002, 0.02]
        for level in (0, 1):
            splitter = model.layers[level].segment_splitter
            clf = splitter.bos_classifier
            x = torch.randn(2, 16, Config.D_MODEL[level], requires_grad=True)
            real = torch.ones(2, 16)
            splitter.forward(x, real, deterministic=True)
            pen = splitter.last_logit_band[0]
            assert float(pen) > 0, float(pen)
            params = [p for p in clf.parameters() if p.requires_grad]
            got = torch.autograd.grad(pen, [x] + params, allow_unused=True)
            assert got[0] is None or float(got[0].abs().max()) == 0.0, "band gradient reached the input"
            # Reference: the same penalty on the attached logits, its gradient on the classifier.
            decided = torch.ones(2, 16, dtype=torch.bool); decided[:, 0] = False
            if splitter.k > 1:
                decided &= (torch.arange(16) % splitter.k == 0).unsqueeze(0)
            ref = bos_logit_band_penalty(clf.logits(x), decided)[0]
            assert abs(float(ref) - float(pen)) < 1e-6, (float(ref), float(pen))
            ref_g = torch.autograd.grad(ref, [x] + params, allow_unused=True)
            assert ref_g[0] is not None and float(ref_g[0].abs().max()) > 0   # the old path did reach it
            moved = 0
            for g, r in zip(got[1:], ref_g[1:]):
                if r is None:
                    continue
                assert g is not None and torch.allclose(g, r, atol=1e-7), "classifier gradient changed"
                moved += int(float(r.abs().max()) > 0)
            assert moved > 0
        # Without gradient (evaluation) no second pass is needed and the value is the same.
        with torch.no_grad():
            splitter = model.layers[0].segment_splitter
            x = torch.randn(2, 16, Config.D_MODEL[0])
            splitter.forward(x, torch.ones(2, 16), deterministic=True)
            assert float(splitter.last_logit_band[0]) > 0
    finally:
        _restore(keep)


def test_mlm_negatives_are_never_the_positive_itself():
    """At level 0 a position with the target's character holds the target's very vector: the MLM
    redraws such a negative. Without content ids the draws are exactly the old loop's."""
    from models.zonkey import Zonkey
    from models.zonkey_layer import draw_mlm_negatives
    torch.manual_seed(0)
    P = 400
    probs = torch.ones(P) / P
    content = torch.randint(0, 5, (P,))            # five "characters", some 80 copies of each
    content[::7] = -1                              # no content: never a collision by content
    pos = torch.randint(0, P, (50,))
    s, left = draw_mlm_negatives(probs, pos, 100, content)
    tgt = content[pos][:, None]
    assert not left.any() and not (s == pos[:, None]).any()
    assert not ((tgt >= 0) & (content[s] == tgt)).any()
    torch.manual_seed(1)
    s1, _ = draw_mlm_negatives(probs, pos, 100)
    torch.manual_seed(1)
    s2 = torch.multinomial(probs, 50 * 100, replacement=True).reshape(50, 100)
    c = s2 == pos.unsqueeze(1)
    while c.any():
        s2[c] = torch.multinomial(probs, int(c.sum().item()), replacement=True)
        c = s2 == pos.unsqueeze(1)
    assert torch.equal(s1, s2)
    _, left3 = draw_mlm_negatives(probs, pos[:3], 10, torch.zeros(P, dtype=torch.long))
    assert left3.all()                             # one character everywhere: nothing to draw
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        texts = torch.full((Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]), 101)   # "eeee..."
        _, losses = model.forward({"full_texts": texts})
        # every negative would be the target itself: none is left, the MLM has nothing to get wrong
        assert float(_t(losses[0]["clean_mlm_loss"])) < 1e-3, float(_t(losses[0]["clean_mlm_loss"]))
    finally:
        _restore(keep)


def test_fake_words_take_their_extent_from_the_splitter():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _new_config()
        Config.NUM_FAKE_NEGATIVES = [4, 0, 0]
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        lay = model.layers[0]
        calls = {"splitter": 0, "head": 0}
        sp_orig, head_orig = lay.segment_splitter.bos_probabilities, lay.compute_bos_probability

        def sp(x, real, *a, **kw):
            if not torch.is_grad_enabled() and x.shape[0] == 4:
                calls["splitter"] += 1
            return sp_orig(x, real, *a, **kw)

        def head(v):
            if not torch.is_grad_enabled() and v.shape[0] == 4:
                calls["head"] += 1
            return head_orig(v)

        lay.segment_splitter.bos_probabilities = sp
        lay.compute_bos_probability = head
        model.forward({"full_texts": _texts(4)})
        assert calls["splitter"] >= 1 and calls["head"] == 0, calls
    finally:
        _restore(keep)


def test_sharpened_sampling():
    """Config.BOS_SAMPLE_LOGIT_SCALE: off, a step draws from bos_probs (the very tensor); s = 2, from
    sigmoid(2 z) on the text, without the cap: p = 0.99 -> 0.9999, p = 0.001 -> 1e-6, 0.5 -> 0.5."""
    import math
    from models.zonkey import Zonkey, aggregate_progress
    from splitter.segment_splitter import SegmentSplitter
    keep = _keep()
    try:
        _new_config()
        z = torch.tensor([[0.0, math.log(99.0), math.log(0.001 / 0.999), 3.0]])
        real = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
        probs = torch.sigmoid(z) * 0.99 * real
        assert SegmentSplitter.sampling_probs(probs, None, real) is probs
        Config.BOS_SAMPLE_LOGIT_SCALE = 2.0
        s = SegmentSplitter.sampling_probs(probs, z, real)[0]
        assert abs(float(s[0]) - 0.5) < 1e-6 and abs(float(s[1]) - 0.9999) < 2e-5 and float(s[2]) < 2e-6 and float(s[3]) == 0.0, s
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        _, losses = model.forward({"full_texts": _texts(5)})
        assert math.isfinite(float(aggregate_progress(losses)[0]))
    finally:
        _restore(keep)


def test_coverage_skips_the_same_text():
    """COVERAGE_SKIP_SAME_TEXT: a window owning the same text is never the nearest neighbour (batch
    and queue); ids below 0 never match, not even each other."""
    import math
    from utils.helper_functions import compute_improved_coverage_loss
    a = torch.tensor([1.0, 0.0])
    a2 = torch.tensor([math.cos(0.02), math.sin(0.02)])           # the same word, nearly the same code
    c = torch.tensor([0.0, 1.0])
    z = torch.stack([a, a2, c]).view(3, 1, 2)
    docs = torch.tensor([0, 1, 2])
    plain = compute_improved_coverage_loss(z, doc_ids=docs)
    same = compute_improved_coverage_loss(z, doc_ids=docs, content_ids=torch.tensor([7, 7, 9]))
    none = compute_improved_coverage_loss(z, doc_ids=docs, content_ids=torch.tensor([-1, -1, 9]))
    assert torch.allclose(none, plain)
    d_ac, d_a2c = math.sqrt(2.0), math.sqrt(2.0 - 2.0 * math.sin(0.02))
    want = (-math.log(d_ac) - math.log(d_a2c) - math.log(d_a2c)) / 3     # a -> c, a2 -> c, c -> a2
    assert abs(float(same) - want) < 1e-5 and float(same) < float(plain), (float(same), want, float(plain))
    q = torch.stack([a2, c])                                          # the queue holds a2 and c
    with_q = compute_improved_coverage_loss(z[:1], doc_ids=docs[:1], memory_queue=q, memory_valid=torch.tensor([True, True]),
                                            content_ids=torch.tensor([7]), memory_ids=torch.tensor([7, 9]))
    assert abs(float(with_q) + math.log(d_ac)) < 1e-5, float(with_q)


def test_mlm_share_mean():
    """MLM_SHARE_MEAN: the share-weighted mean over the masked positions. With every share 1 it is
    the old value; with every share 0.5 the old value doubles (the old divisor counted positions)."""
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        model = Zonkey(); model.train()
        lay = model.layers[0]
        D, docs, T, B, L = Config.D_MODEL[0], 2, 24, 4, 8
        doc_seq = lay.norm_tokens(torch.randn(docs, T, D))
        pos = torch.zeros(B, L, 2, dtype=torch.long)
        for w in range(B):
            pos[w, :, 0] = w // 2
            pos[w, :, 1] = (w % 2) * L + torch.arange(L)
        windows = doc_seq[pos[..., 0], pos[..., 1]]
        real = torch.ones(B, L)
        out = {}
        for flag in (False, True):
            Config.MLM_SHARE_MEAN = flag
            for share in (1.0, 0.5):
                torch.manual_seed(3)
                out[flag, share] = float(lay.calculate_mlm_loss(windows, real, torch.full((B, L), share), doc_seq,
                                                                torch.ones(docs, T), pos, replacement_prob=0.5, num_negatives=10))
        assert abs(out[True, 1.0] - out[False, 1.0]) < 1e-5 * max(1.0, out[False, 1.0]), out
        assert abs(out[True, 0.5] - 2 * out[False, 0.5]) < 1e-5 * max(1.0, out[True, 0.5]), out
    finally:
        _restore(keep)


def test_exact_arc_path_term():
    """ARC_PATH_EXACT: at levels >= 1 the path term scores on the arc, so its fraction t must be found
    on the arc. An answer on the way at a 110-degree move then scores about 0; with the chord's t
    (the default) the true child's point lagged by up to 10 degrees and it did not."""
    import math
    import torch.nn.functional as F
    from losses.reconstruction import calculate_reconstruction_loss
    from utils.helper_functions import slerp
    keep = _keep()
    try:
        _new_config()
        torch.manual_seed(0)
        B, L, D = 4, 5, 24
        t_u = F.normalize(torch.randn(B, L, D), dim=-1)
        side = torch.randn(B, L, D)
        side = F.normalize(side - (side * t_u).sum(-1, keepdim=True) * t_u, dim=-1)
        w = math.radians(110.0)
        p_u = math.cos(w) * t_u + math.sin(w) * side
        real, share = torch.ones(B, L), torch.ones(B, L)

        def path(f, exact):
            Config.ARC_PATH_EXACT = exact
            answer = slerp(p_u, t_u, torch.full((B,), f)) * 3.0
            progress = {}
            torch.manual_seed(5)
            calculate_reconstruction_loss(answer, real, t_u * 3.0, share, previous_denoised=p_u * 3.0, path_weight=1.0,
                                          metric_out=progress)
            return float(progress["path_ce"]), float(progress["path_t"])
        for f in (0.3, 0.5, 0.7, 0.9):
            ce_x, t_x = path(f, True)
            ce_c, t_c = path(f, False)
            assert ce_x < 1e-3 and abs(t_x - f) < 1e-3, (f, ce_x, t_x)
            assert ce_c > ce_x + 0.05, (f, ce_c, ce_x, t_c)
        ce_prev, t_prev = path(0.0, True)
        assert abs(ce_prev - math.log(1 + 63)) < 0.05 and t_prev < 1e-3, (ce_prev, t_prev)
    finally:
        _restore(keep)


def test_trainer_steps():
    from models.zonkey import PlZonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _new_config()
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.MUON_NEURON_NORM = True
        torch.manual_seed(0)
        pl = PlZonkey()
        opt = pl.configure_optimizers()["optimizer"]
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        model = pl.model
        model.train()
        assert all(id(p) in in_opt for lay in model.layers for p in lay.decompressor.parameters())
        seen = []
        for step in range(6):
            _, losses = model.forward({"full_texts": _texts(20 + step)})
            total, _ = aggregate_leveled_losses(losses)
            assert torch.isfinite(total)
            seen.append((float(aggregate_progress(losses)[0]), float(_t(losses[1]["layer_clean_bos_loss"])),
                         float(_t(losses[1]["metric_draft_existence_mae"]))))
            total.backward()
            assert all(p.grad is not None for lay in model.layers for p in lay.decompressor.parameters()), "unused Decompressor weights"
            opt.step()
            opt.zero_grad(set_to_none=True)
            for layer in model.layers:
                layer.push_clean_to_queue()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        return seen
    finally:
        _restore(keep)


if __name__ == "__main__":
    test_isolated_prefix()
    test_off_by_default()
    test_the_encoder_draft()
    test_existence_is_read_again_after_every_layer()
    test_the_loss_of_the_estimates_between_the_layers()
    test_level_2_does_not_reach_level_0()
    test_a_checkpoint_of_the_decoder_layer_loads()
    test_the_ar_pass_and_generation_are_unchanged_in_kind()
    test_max_bos_prob()
    test_padding_label_is_reachable()
    test_bos_logit_band()
    test_band_gradient_stays_in_the_classifier()
    test_mlm_negatives_are_never_the_positive_itself()
    test_fake_words_take_their_extent_from_the_splitter()
    test_sharpened_sampling()
    test_coverage_skips_the_same_text()
    test_mlm_share_mean()
    test_exact_arc_path_term()
    seen = test_trainer_steps()
    print("ok (6 trainer steps: loss/progress %s; level-1 loss of the estimates between the layers %s)" % (
        ", ".join("%.3f" % s[0] for s in seen), ", ".join("%.3f" % s[1] for s in seen)))
