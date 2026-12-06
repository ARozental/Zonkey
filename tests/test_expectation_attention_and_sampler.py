"""CPU checks for three settings, all off by default:

Config.PROBABILISTIC_ATTENTION "expectation": in the Compressor, the Decompressor and the Denoiser
a soft existence enters the attention as the average over where the unit ends
(models.transformer.expectation_attention_weights), not as a bias inside the softmax.

Config.COMPRESSOR_CONV_LEFT_ONLY: the Compressor's convolution reads to the left only.

Config.AR_SAMPLER_WEIGHT: the level below is the sampling head of the AR pass. In training it
denoises the true child with the prediction as its self-condition; in generation its sampler
starts from noise with the prediction as the self-condition of every step
(generate(condition=...), ar_generate(feedback="sample")).

Run: python tests/test_expectation_attention_and_sampler.py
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


def _keep():
    return {k: getattr(Config, k) for k in dir(Config) if k.isupper()}


def _restore(keep):
    for k, v in keep.items():
        setattr(Config, k, v)


def _texts(seed=1):
    torch.manual_seed(seed)
    return torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))


def _config(cap=True, sampler=(0.0, 0.1, 0.1), rec=(0.0, 0.025, 0.025)):
    base._stacked_config()
    Config.RATE_TERM = "price"
    Config.COMPRESSION_PENALTY = [0.5, 0.5, 0.4]
    Config.MISSED_BOUNDARY = None
    Config.MAX_BOS_PROB = 0.99
    Config.AR_WEIGHT = [0.0, 0.1, 0.1]
    Config.AR_RECONSTRUCTION_WEIGHT = list(rec)
    Config.AR_SAMPLER_WEIGHT = None if sampler is None else list(sampler)
    Config.AR_RANDOM_NEGATIVES = 16
    Config.AR_GUESS_WEIGHT = 0.0
    Config.AR_SAMPLE_STEPS = 4
    Config.PROBABILISTIC_ATTENTION = "expectation" if cap else "bias"
    Config.COMPRESSOR_CONV_LEFT_ONLY = bool(cap)


def _survival(B, T, seed=0):
    """Existences as the model has them: ones on a prefix, then a non-increasing curve."""
    g = torch.Generator().manual_seed(seed)
    bos = torch.rand(B, T, generator=g) * 0.6
    bos[:, :3] = 0.0
    p = torch.cumprod(1.0 - bos, dim=1)
    if B > 1:      # a sharp unit: one boundary at 0.99, then another
        p[1] = torch.tensor([1.0] * 5 + [0.01] * 2 + [0.0001] * (T - 7))
    if B > 2:      # a window that ends in padding
        p[2] = torch.tensor([1.0] * 6 + [0.0] * (T - 6))
    return p


def _brute_force(scores, p, allowed=None):
    B, H, T, _ = scores.shape
    if allowed is not None:
        scores = scores.masked_fill(~allowed[None, None], float("-inf"))
    out = torch.zeros_like(scores)
    mass = (p - torch.cat([p[:, 1:], torch.zeros(B, 1, dtype=p.dtype)], dim=1)).clamp_min(0)
    for b in range(B):
        for q in range(T):
            if p[b, q] <= 0:
                continue
            for e in range(q, T):
                share = mass[b, e] / p[b, q]              # P(the unit ends at e | q exists)
                if share > 0:
                    out[b, :, q, :e + 1] += share * torch.softmax(scores[b, :, q, :e + 1], dim=-1)
    return out


def test_weights_are_the_expectation_over_the_units_end():
    from models.transformer import expectation_attention_weights
    torch.manual_seed(0)
    B, H, T = 3, 2, 9
    scores = torch.randn(B, H, T, T) * 3
    p = _survival(B, T)
    w = expectation_attention_weights(scores, p)
    assert w.dtype == torch.float32 and w.shape == scores.shape
    assert float((w - _brute_force(scores, p)).abs().max()) < 1e-5
    rows = w.sum(-1)
    exists = (p > 0)[:, None, :].expand_as(rows)
    assert float((rows[exists] - 1.0).abs().max()) < 1e-5, "every existing query's weights sum to one"
    assert float(w[~exists[:, :, :, None].expand_as(w)].abs().max()) == 0.0, "a query that does not exist reads nothing"
    # a key behind the query gets at most existence[k] / existence[q], whatever its score
    cap = p[:, None, None, :] / p[:, None, :, None].clamp_min(1e-20)
    behind = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)[None, None] & exists[:, :, :, None]
    assert bool((w <= cap + 1e-6)[behind.expand_as(w)].all())
    # ... and so do all the keys from k on together
    from_k_on = w.flip(-1).cumsum(-1).flip(-1)
    assert bool((from_k_on <= cap + 1e-5)[behind.expand_as(w)].all())
    # an existence that rises again is not a survival function: the rows are distributions anyway
    odd = torch.tensor([[1.0, 1.0, 0.4, 0.7, 0.7, 0.1, 0.3, 0.0, 0.0]])
    rows = expectation_attention_weights(scores[:1], odd).sum(-1)
    assert float((rows[..., :7] - 1.0).abs().max()) < 1e-5 and float(rows[..., 7:].abs().max()) == 0.0


def test_with_the_decoding_stacks_prefix_wall():
    """The decoding stacks' layout: a prefix that reads only itself, and (Decompressor) sequence
    positions that read the prefix and themselves only."""
    from models.transformer import expectation_attention_weights, ProbabilisticAttention
    torch.manual_seed(3)
    B, H, T, prefix = 3, 2, 10, 3
    scores = torch.randn(B, H, T, T) * 3
    p = _survival(B, T)
    p[2] = torch.tensor([1.0] * 7 + [0.0] * (T - 7))
    for apart in (False, True):
        allowed = torch.ones(T, T, dtype=torch.bool)
        allowed[:prefix, prefix:] = False
        if apart:
            allowed[prefix:, prefix:] = False
            allowed.fill_diagonal_(True)
        w = expectation_attention_weights(scores, p, allowed)
        assert float((w - _brute_force(scores.double(), p.double(), allowed).float()).abs().max()) < 1e-5, apart
        assert float(w[~allowed[None, None].expand_as(w)].abs().max()) == 0.0
        exists = (p > 0)[:, None, :].expand(B, H, T)
        assert float((w.sum(-1)[exists] - 1.0).abs().max()) < 1e-5
    keep = _keep()
    try:
        base._stacked_config()
        torch.manual_seed(0)
        attn = ProbabilisticAttention(32, 4, max_seq_len=16)
        x = torch.randn(2, T, 32)
        soft, hard = _survival(2, T), torch.ones(2, T)
        for apart in (False, True):
            attn.existence_rule = "bias"
            plain_soft = attn(x, existence_probs=soft, isolated_prefix=prefix, queries_apart=apart)
            plain_hard = attn(x, existence_probs=hard, isolated_prefix=prefix, queries_apart=apart)
            attn.existence_rule = "expectation"
            new_soft = attn(x, existence_probs=soft, isolated_prefix=prefix, queries_apart=apart)
            new_hard = attn(x, existence_probs=hard, isolated_prefix=prefix, queries_apart=apart)
            assert torch.allclose(new_hard, plain_hard, atol=1e-5), apart      # 0/1 existence: the same weights
            # positions that read the prefix and themselves only have nothing behind them to discount
            assert torch.allclose(new_soft, plain_soft, atol=1e-5) is apart, apart
    finally:
        _restore(keep)


def test_existences_of_zero_and_one_give_the_masked_softmax():
    from models.transformer import expectation_attention_weights
    torch.manual_seed(1)
    B, H, T = 2, 3, 8
    scores = torch.randn(B, H, T, T) * 3
    p = torch.ones(B, T)
    p[1, 5:] = 0.0
    w = expectation_attention_weights(scores, p)
    want = torch.softmax(scores.masked_fill(~(p > 0)[:, None, None, :], float("-inf")), dim=-1)
    assert float((w[0] - want[0]).abs().max()) < 1e-6
    assert float((w[1][:, :5] - want[1][:, :5]).abs().max()) < 1e-6


def test_a_head_cannot_undo_the_discount():
    """The old rule put log(existence ratio) inside the softmax: a head that scores the key behind
    a boundary 20 above the rest reads it at full weight. Under the expectation it gets 1%."""
    from models.transformer import expectation_attention_weights
    T = 9
    p = _survival(2, T)[1:2]                              # 1 x5, 0.01 x2, 0.0001 x2
    scores = torch.zeros(1, 1, T, T)
    scores[..., 5] = 20.0                                 # every query wants position 5
    w = expectation_attention_weights(scores, p)
    assert float((w[0, 0, :5, 5] - 0.01).abs().max()) < 1e-4
    assert float((w[0, 0, :5, :5].sum(-1) - 0.99).abs().max()) < 1e-4, "the rest stays on the unit's own keys"
    log_p = torch.log(p.clamp_min(1e-20))
    old = torch.softmax(scores + torch.triu(log_p[:, None, :] - log_p[:, :, None], diagonal=1)[:, None], dim=-1)
    assert float(old[0, 0, :5, 5].min()) > 0.99
    # positions behind the boundary read each other in full, and the unit before them
    assert float(w[0, 0, 6, 5]) > 0.99
    # the same head at any strength: one percent, the rest shared by the unit's keys, rows of one
    for gap in (5.0, 29.0, 31.0, 100.0, 1e4):
        scores = torch.zeros(1, 1, T, T)
        scores[..., 5] = gap
        scores[..., 2] = 1.0                                  # among the unit's keys, key 2 is preferred
        w = expectation_attention_weights(scores, p)
        assert float((w.sum(-1) - 1.0).abs().max()) < 1e-5, gap
        assert float(w[0, 0, :5, 5].max()) <= 0.01 + 1e-6, gap
        if gap < 29.5:                                        # exact
            assert float((w - _brute_force(scores.double(), p.double()).float()).abs().max()) < 1e-5, gap
        else:                                                 # 1% behind the boundary, the unit's keys evenly
            assert float((w[0, 0, :5, 5] - 0.01).abs().max()) < 1e-5, gap
            assert float((w[0, 0, :5, :5] - 0.99 / 5).abs().max()) < 1e-4, gap


def test_gradients_are_finite_and_reach_the_existence():
    from models.transformer import expectation_attention_weights
    torch.manual_seed(2)
    B, H, T = 3, 2, 9
    scores = (torch.randn(B, H, T, T) * 4).requires_grad_(True)
    p = _survival(B, T).requires_grad_(True)
    values = torch.randn(B, H, T, 5)
    (expectation_attention_weights(scores, p) @ values).pow(2).sum().backward()
    assert torch.isfinite(scores.grad).all() and torch.isfinite(p.grad).all()
    assert float(p.grad[0].abs().sum()) > 0, "the Splitter learns from what the Compressor reads"
    # extreme scores stay finite too, in the values and in both gradients
    for scale in (30.0, 200.0, 5000.0):
        wild = (torch.randn(2, 2, T, T) * scale).requires_grad_(True)
        soft = _survival(2, T).requires_grad_(True)
        out = expectation_attention_weights(wild, soft)
        assert torch.isfinite(out).all() and float(out.max()) <= 1.0 + 1e-5 and float(out.min()) >= 0.0
        (out @ torch.randn(2, 2, T, 5)).pow(2).sum().backward()
        assert torch.isfinite(wild.grad).all() and torch.isfinite(soft.grad).all(), scale


def test_the_attention_layer_uses_it_only_when_told():
    from models.transformer import ProbabilisticAttention
    keep = _keep()
    try:
        base._stacked_config()
        torch.manual_seed(0)
        attn = ProbabilisticAttention(32, 4, max_seq_len=16)
        x = torch.randn(2, 9, 32)
        p = _survival(2, 9)
        assert attn.existence_rule == "bias"
        plain = attn(x, existence_probs=p)
        attn.existence_rule = "expectation"
        capped = attn(x, existence_probs=p)
        assert capped.shape == plain.shape and torch.isfinite(capped).all()
        assert not torch.allclose(capped, plain, atol=1e-5)
        # the causal (AR) read and the read without existences are not touched
        attn.existence_rule = "bias"
        causal_plain, none_plain = attn(x, existence_probs=torch.ones(2, 9), causal=True), attn(x)
        attn.existence_rule = "expectation"
        assert torch.equal(attn(x, existence_probs=torch.ones(2, 9), causal=True), causal_plain)
        assert torch.equal(attn(x), none_plain)
        # with every position in the unit both rules are the plain softmax
        ones = torch.ones(2, 9)
        attn.existence_rule = "bias"
        a = attn(x, existence_probs=ones)
        attn.existence_rule = "expectation"
        assert torch.allclose(attn(x, existence_probs=ones), a, atol=1e-5)
    finally:
        _restore(keep)


def test_left_only_convolution():
    from models.zonkey_layer import ResidualConv1d
    torch.manual_seed(0)
    x = torch.randn(2, 10, 16)
    y = x.clone()
    y[:, 6:] = torch.randn(2, 4, 16)                      # everything from position 6 on changes
    centred, left = ResidualConv1d(16), ResidualConv1d(16, left_only=True)
    assert [tuple(p.shape) for p in centred.parameters()] == [tuple(p.shape) for p in left.parameters()]
    assert left(x).shape == x.shape
    assert torch.allclose(left(x)[:, :6], left(y)[:, :6], atol=1e-6), "positions before 6 must not see position 6"
    assert not torch.allclose(centred(x)[:, 5], centred(y)[:, 5], atol=1e-6), "the centred kernel reads position i + 1"


def _tail_share(layer, seed=0):
    """How much of a code's sensitivity to its window comes from the positions behind the unit:
    gradient norm of the code w.r.t. those inputs over the norm w.r.t. the unit's own inputs."""
    torch.manual_seed(seed)
    n, L, d = 6, Config.MAX_SEQ_LENGTHS[layer.level], Config.D_MODEL[layer.level]
    x = layer.norm_tokens(torch.randn(n, L, d)).requires_grad_(True)
    own = 4
    p = torch.cat([torch.ones(n, own), torch.full((n, 2), 0.01), torch.full((n, L - own - 2), 0.0001)], dim=1)
    code = layer.compress(x, p)
    probe = torch.randn_like(code)
    (g,) = torch.autograd.grad((code * probe).sum(), x)
    return float(g[:, own:].norm() / g[:, :own].norm())


def test_the_code_barely_moves_with_the_text_behind_its_unit():
    from models.zonkey import Zonkey
    from models.transformer import ProbabilisticAttention
    keep = _keep()
    try:
        shares = {}
        for cap in (False, True):
            _config(cap=cap)
            torch.manual_seed(0)
            model = Zonkey()
            model.train()
            for layer in model.layers:
                want = "expectation" if cap else "bias"
                for stack in (layer.compressor, layer.decompressor, layer.denoiser):
                    rules = [m.existence_rule for m in stack.modules() if isinstance(m, ProbabilisticAttention)]
                    # (without DECOMPRESSOR_ENCODER the Decompressor is causal and has no such layer)
                    assert (rules or stack is layer.decompressor) and all(r == want for r in rules), (cap, rules)
                # the Splitter's own stack only sees existences of 0 and 1: left on the fused kernel
                assert all(m.existence_rule == "bias" for m in layer.segment_splitter.modules()
                           if isinstance(m, ProbabilisticAttention))
                assert layer.local_feature_extractor.left_only is cap
            shares[cap] = [_tail_share(layer) for layer in model.layers]
        for l in range(3):
            assert shares[True][l] < 0.05, (l, shares)
            assert shares[True][l] < shares[False][l] / 3, (l, shares)
        return shares
    finally:
        _restore(keep)


def test_sampler_term_in_the_model():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _config(cap=True)
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        for layer in model.layers:
            layer.diagnostics_this_step = True
        assert model.layers[0].ar_time_token is not None and model.layers[1].ar_time_token is not None
        _, losses = model.forward({"full_texts": _texts()})
        assert not any(k.startswith("ar_") for k in losses[0])
        for l in (1, 2):
            for k in ("ar_loss", "ar_reconstruction_loss", "ar_sampler_loss", "metric_ar_sampler_unweighted"):
                assert k in losses[l] and torch.isfinite(_t(losses[l][k])), (l, k)
            assert "ar_sampler_unweighted" not in losses[l], "the unweighted loss must not be summed a second time"
            assert float(_t(losses[l]["ar_sampler_loss"])) > 0
            assert abs(float(_t(losses[l]["ar_sampler_loss"])) - 0.1 * float(_t(losses[l]["metric_ar_sampler_unweighted"]))) < 1e-5
            assert 0.0 <= float(_t(losses[l]["metric_code_tail_dependence_deg"])) <= 180.0
        for k in ("metric_ar_sampler_char_acc", "metric_ar_sampler_char_acc_noise", "metric_ar_sampler_char_acc_noise_plain"):
            assert 0.0 <= float(_t(losses[1][k])) <= 1.0, k
        for k in ("metric_ar_sampler_cos", "metric_ar_sampler_cos_noise", "metric_ar_sampler_cos_noise_plain"):
            assert -1.0 <= float(_t(losses[2][k])) <= 1.0, k
        assert 0.0 <= float(_t(losses[0]["metric_code_tail_dependence_deg"])) <= 180.0
        for l in range(3):
            assert 0.0 <= float(_t(losses[l]["metric_bos_undecided_share"])) <= 1.0

        # what the sampler term of level 1 reaches: the level below's decoding module (through its
        # self-condition projection and the AR token) and this level's AR pass (its denoiser)
        low, top = model.layers[0], model.layers[1]
        term = _t(losses[1]["ar_sampler_loss"])

        def reached(params):
            g = torch.autograd.grad(term, params, allow_unused=True, retain_graph=True)
            return any(x is not None and float(x.abs().sum()) > 0 for x in g)

        assert reached(list(low.denoiser.parameters())), "the level below learns to denoise given a prediction"
        assert reached(list(low.self_cond_proj.parameters())), "the prediction enters as the self-condition"
        assert reached([low.ar_time_token])
        assert reached(list(top.denoiser.parameters())), "the AR pass learns from how its prediction is decoded"
        assert reached(list(low.compressor.parameters())), "and so do the codes it reads: the Compressor below"
        assert not reached(list(model.layers[2].denoiser.parameters()))

        # on top of the level's mean, outside loss/progress
        stripped = [{k: v for k, v in ld.items() if k != "ar_sampler_loss"} for ld in losses]
        assert torch.allclose(aggregate_progress(losses)[0], aggregate_progress(stripped)[0])
        total, levels = aggregate_leveled_losses(losses)
        _, levels0 = aggregate_leveled_losses(stripped)
        for l in (1, 2):
            n = sum(1 for k, v in stripped[l].items()
                    if not (k.startswith("metric_") or k == "avg_bos_prob" or k.startswith(("ar_", "layer_", "reg_")))
                    and (torch.is_tensor(v) or hasattr(v, "tensor")))
            assert torch.allclose(levels[l], levels0[l] + _t(losses[l]["ar_sampler_loss"]) / n, rtol=1e-5, atol=1e-6), l
        total.backward()
        assert torch.isfinite(total)
        assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    finally:
        _restore(keep)


def test_sampler_term_alone_and_off():
    """AR_SAMPLER_WEIGHT without AR_RECONSTRUCTION_WEIGHT still builds the AR token and the term;
    without either nothing of it exists."""
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _config(cap=False, sampler=(0.0, 0.1, 0.0), rec=(0.0, 0.0, 0.0))
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        assert model.layers[0].ar_time_token is not None and model.layers[1].ar_time_token is None
        _, losses = model.forward({"full_texts": _texts()})
        assert "ar_sampler_loss" in losses[1] and "ar_reconstruction_loss" not in losses[1]
        assert "ar_sampler_loss" not in losses[2]

        _config(cap=False, sampler=None, rec=(0.0, 0.025, 0.025))
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        _, losses = model.forward({"full_texts": _texts()})
        for l in (1, 2):
            assert "ar_sampler_loss" not in losses[l] and not any(k.startswith("metric_ar_sampler") for k in losses[l])
            assert "ar_reconstruction_loss" in losses[l]
    finally:
        _restore(keep)


def test_defaults_are_off():
    keep = _keep()
    try:
        assert Config.PROBABILISTIC_ATTENTION == "bias" and Config.COMPRESSOR_CONV_LEFT_ONLY is False and Config.AR_SAMPLER_WEIGHT is None
    finally:
        _restore(keep)


def test_conditioned_sampler_and_sampled_generation():
    import contextlib
    import io
    from models.zonkey import PlZonkey
    keep = _keep()
    try:
        _config(cap=True)
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.PRINT_EVERY_N_STEPS = 5
        Config.SAMPLE_STEPS = [6, 6, 6]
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
        with torch.no_grad():
            for layer in model.layers[:2]:
                layer.ar_time_token.normal_(0.0, 0.5)        # zero at init: make its use visible
        for N in (1, 2):
            layer, lower = model.layers[N], model.layers[N - 1]
            D = Config.D_MODEL[N]
            kids = leveled[N - 1][0]
            cond = layer._reshape_as_lower_compressed(layer.norm_tokens(kids[:2].unsqueeze(0))[0])
            torch.manual_seed(5)
            seq, mask, real = lower.generate(condition=cond, noise_level=1.0, num_diffusion_steps=4)
            assert seq.shape[0] == 2 and real.shape[0] == 2 and torch.isfinite(seq).all()
            torch.manual_seed(5)
            same, _, _ = lower.generate(condition=cond, noise_level=1.0, num_diffusion_steps=4)
            assert torch.allclose(seq, same, atol=1e-5), "the same noise and condition give the same sample"
            torch.manual_seed(6)
            noise2, _, _ = lower.generate(condition=cond, noise_level=1.0, num_diffusion_steps=4)
            assert not torch.allclose(seq, noise2, atol=1e-4), "another noise draw gives another sample"
            torch.manual_seed(5)
            other, _, _ = lower.generate(condition=cond.roll(1, dims=0) * 1.0 + 0.5 * torch.randn_like(cond),
                                         noise_level=1.0, num_diffusion_steps=4)
            assert not torch.allclose(seq, other, atol=1e-5), "the condition must reach the sample"
            torch.manual_seed(5)
            plain, _, _ = lower.generate(batch_size=2, noise_level=1.0, num_diffusion_steps=4)
            assert not torch.allclose(seq, plain, atol=1e-5)

            torch.manual_seed(7)
            a = layer.ar_generate(4, prompt=kids[:3], feedback="sample")
            assert a.shape == (4, D) and torch.isfinite(a).all()
            torch.manual_seed(8)
            b = layer.ar_generate(4, prompt=kids[:3], feedback="sample")
            assert not torch.allclose(a, b, atol=1e-4), "sampled children differ from draw to draw"
            assert layer.ar_generate(3, prompt=None, feedback="sample", sample_steps=2).shape == (3, D)
            # the deterministic modes are as they were
            assert torch.equal(layer.ar_generate(3, prompt=kids[:3]), layer.ar_generate(3, prompt=kids[:3]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pl._print_samples(batch, 5)
        text = out.getvalue()
        for N in (1, 2):
            assert f"AR level {N}: a SAMPLED continuation of the prompt" in text, text[-1500:]
            assert f"AR level {N}: SAMPLED from the start of a document" in text
        assert "the sample print failed" not in text, text[-3000:]
    finally:
        _restore(keep)


def test_trainer_steps_with_both_switches():
    from models.zonkey import PlZonkey, aggregate_leveled_losses
    keep = _keep()
    try:
        _config(cap=True)
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.MUON_NEURON_NORM = True
        Config.ONE_LEVEL_GRADIENTS = True
        torch.manual_seed(0)
        pl = PlZonkey()
        opt = pl.configure_optimizers()["optimizer"]
        model = pl.model
        model.train()
        seen = []
        for step in range(4):
            _, losses = model.forward({"full_texts": _texts(20 + step)})
            total, _ = aggregate_leveled_losses(losses)
            assert torch.isfinite(total)
            seen.append(float(_t(losses[1]["ar_sampler_loss"])))
            total.backward()
            assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            opt.step()
            opt.zero_grad(set_to_none=True)
            for layer in model.layers:
                layer.push_clean_to_queue()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        return seen
    finally:
        _restore(keep)


if __name__ == "__main__":
    test_weights_are_the_expectation_over_the_units_end()
    test_existences_of_zero_and_one_give_the_masked_softmax()
    test_with_the_decoding_stacks_prefix_wall()
    test_a_head_cannot_undo_the_discount()
    test_gradients_are_finite_and_reach_the_existence()
    test_the_attention_layer_uses_it_only_when_told()
    test_left_only_convolution()
    shares = test_the_code_barely_moves_with_the_text_behind_its_unit()
    test_defaults_are_off()
    test_sampler_term_in_the_model()
    test_sampler_term_alone_and_off()
    test_conditioned_sampler_and_sampled_generation()
    seen = test_trainer_steps_with_both_switches()
    print("ok (share of a code's sensitivity that comes from behind its unit, levels 0-2: bias rule %s, expectation rule %s; "
          "sampler loss over four trainer steps %s)"
          % ([round(x, 3) for x in shares[False]], [round(x, 4) for x in shares[True]], [round(x, 3) for x in seen]))
