"""CPU checks for the fixes made after the audit of the three-level run (475k): the identifiability
gate against a fixed pool, ownership shares at the end of a full buffer, the self-condition drawn
independently of the state's centre, the boundary head reading the draft, the sampler's
self-condition switch.

Run: python tests/test_fixes_l3.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default_config import Config

Config.DEVICE = "cpu"
Config.COMPILE_TRANSFORMER_STACKS = False

import torch
import torch.nn.functional as F


def _three_level_config():
    Config.AGENT_LEVELS = 3
    Config.D_MODEL = [32, 128, 128]
    Config.TOKEN_EMBEDDING_SIZE = 32
    Config.COMPRESSION_VECTORS = [4, 4, 4]
    Config.NUM_HEADS = [4, 4, 4]
    Config.MAX_SEQ_LENGTHS = [12, 12, 16]
    Config.MAX_DOC_LENGTHS = [64, 24, 8, 4]
    Config.MAX_SEQUENCES_PER_BATCH = [48, 16, 8]
    Config.NUM_UPWARD_LAYERS = [1, 1, 1]
    Config.NUM_DENOISER_LAYERS = [1, 1, 1]
    Config.NUM_DECOMPRESSOR_LAYERS = [1, 1, 1]
    for key in ("COVERAGE_WEIGHT", "COMPRESSION_PENALTY", "MLM_WEIGHT", "DIRTY_MLM_WEIGHT", "DIRTY_RECONSTRUCTION_WEIGHT",
                "CLEAN_RECONSTRUCTION_WEIGHT", "NOISE_STEP_SIZE", "NOISE_LAST_STEP_SIZE", "DRIFTING_QUEUE_SIZE",
                "EXISTS_WEIGHT", "FLOW_VELOCITY_WEIGHT", "INTERFACE_CONSISTENCY_WEIGHT", "NUM_FAKE_NEGATIVES"):
        v = list(getattr(Config, key))
        setattr(Config, key, (v + [v[-1]] * 3)[:3])
    Config.DRIFTING_QUEUE_SIZE = [64, 64, 64]
    Config.NUM_FAKE_NEGATIVES = [0, 0, 0]
    Config.STITCHER_REFINE = False
    Config.IDENTIFIABILITY_POOL = None
    Config.BOUNDARY_HEAD_READS_DRAFT = None
    Config.SAMPLE_SELF_COND = None
    Config.SHARE_TOTAL_FLOOR = 0.01
    Config.DIRTY_SELF_COND_PROB = 0.5


def _model(seed=0):
    from models.zonkey import Zonkey
    _three_level_config()
    torch.manual_seed(seed)
    return Zonkey()


def test_gate_against_a_fixed_pool_does_not_shrink_with_the_batch():
    m = _model()
    layer = m.layers[1]

    def mean_gate(n, pool, seed=3):
        torch.manual_seed(seed)
        Config.IDENTIFIABILITY_POOL = pool
        codes = F.normalize(torch.randn(n, 4, 128).reshape(n, -1), dim=-1)
        est = F.normalize(codes + 0.9 * F.normalize(torch.randn_like(codes), dim=-1), dim=-1)   # ~42 degrees off
        ids = torch.arange(n)
        return float(layer._identifiability(est.view(n, 4, 128), codes.view(n, 4, 128), ids).mean())

    whole_small, whole_big = mean_gate(128, None), mean_gate(4096, None)
    pool_small, pool_big = mean_gate(128, [64, 64, 64]), mean_gate(4096, [64, 64, 64])
    assert whole_big < 0.5 * whole_small, (whole_small, whole_big)          # the defect: the gate falls with the batch
    assert abs(pool_big - pool_small) < 0.1 * pool_small, (pool_small, pool_big)
    assert abs(mean_gate(48, [64, 64, 64]) - mean_gate(48, None)) < 1e-6    # a batch within the pool: unchanged
    Config.IDENTIFIABILITY_POOL = None
    print(f"gate: whole batch {whole_small:.3f} (n=128) -> {whole_big:.3f} (n=4096); pool of 64: {pool_small:.3f} -> {pool_big:.3f}")


def test_gate_pool_counts_the_same_source_once():
    m = _model()
    layer = m.layers[1]
    torch.manual_seed(0)
    n = 200
    codes = F.normalize(torch.randn(n, 512), dim=-1)
    codes[1::2] = codes[0::2]                         # every code twice, with the same content id
    est = F.normalize(codes + 0.01 * F.normalize(torch.randn_like(codes), dim=-1), dim=-1)   # 0.6 degrees off
    Config.IDENTIFIABILITY_POOL = [64, 64, 64]
    torch.manual_seed(1)
    g = layer._identifiability(est.view(n, 4, 128), codes.view(n, 4, 128), torch.arange(n) // 2)
    torch.manual_seed(1)
    g_distinct = layer._identifiability(est.view(n, 4, 128), codes.view(n, 4, 128), torch.arange(n))
    Config.IDENTIFIABILITY_POOL = None
    assert float(g.min()) > 0.99 and float(g.max()) <= 1.0, (float(g.min()), float(g.max()))
    assert float(g_distinct.min()) < 0.6, float(g_distinct.min())     # without the ids the copy halves the gate
    print("gate pool: a copy of the source drawn into the pool counts as the source; never above 1")


class _Fixed(torch.nn.Module):
    """A boundary classifier that returns given probabilities."""
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return self.p.clone()


def _splitter_shares(floor):
    """One document that fills the buffer, a certain boundary every 4 tokens."""
    m = _model()
    sp = m.layers[1].segment_splitter
    L, T = sp.max_sentence_length, Config.MAX_DOC_LENGTHS[1]
    p = torch.full((1, T), Config.EPS)
    p[0, ::4] = 1 - Config.EPS
    sp.bos_classifier = _Fixed(p)
    Config.SHARE_TOTAL_FLOOR = floor
    out = sp(torch.randn(1, T, 128), torch.ones(1, T), deterministic=True)
    Config.SHARE_TOTAL_FLOOR = 0.01
    share, pos, starts = out[3], out[7], out[10]
    return share, pos[..., 1], starts, L, T


def test_no_window_owns_the_tokens_behind_the_last_start_of_a_full_buffer():
    share_old, pos, starts, L, T = _splitter_shares(0.0)
    share_new, _, _, _, _ = _splitter_shares(0.01)
    last_start = int(starts.max())
    assert last_start < T - L                           # no window starts in the last window length
    orphan = pos >= last_start + 4                      # tokens behind the last window's own unit
    owned = ~orphan
    assert float(share_old[orphan].max()) > 0.9, "the defect: full share at an existence of 1e-4"
    assert float(share_new[orphan].max()) <= 0.011, float(share_new[orphan].max())
    assert torch.allclose(share_new[owned], share_old[owned], atol=1e-6)     # everything else is untouched
    tot = torch.zeros(T).index_add_(0, pos.reshape(-1).clamp(max=T - 1), share_new.reshape(-1))
    assert float(tot.max()) <= 1 + 1e-5
    print(f"shares: tokens behind the last start had share {float(share_old[orphan].max()):.2f}, now at most {float(share_new[orphan].max()):.3f}")


def _merged_pass_rows(p_sc, seed=5):
    """Run a training forward of the merged generative pass; per window of level 1: was the state
    centred on the true code, and did it carry the self-condition?"""
    m = _model(seed)
    Config.FM_PASS, Config.DIRTY_TRUE_CODE_PROB, Config.DIRTY_FLOW_LOSS = False, 0.5, True
    Config.DIRTY_SELF_COND_PROB = p_sc
    layer = m.layers[1]
    seen = {}
    orig = layer.denoise_and_reconstruct

    def spy(*a, **k):
        if k.get("x0_target") is not None and not k.get("clean", False):
            seen["fresh"] = (a[0] - k["x0_target"]).abs().flatten(1).amax(1) < 1e-6
            seen["keep"] = k.get("self_cond_keep")
        return orig(*a, **k)
    layer.denoise_and_reconstruct = spy
    torch.manual_seed(seed)
    texts = torch.randint(1, Config.TOKENIZER_VOCAB_SIZE_CHARS, (4, Config.MAX_DOC_LENGTHS[0]))
    m.forward({"full_texts": texts})
    Config.FM_PASS, Config.DIRTY_TRUE_CODE_PROB, Config.DIRTY_FLOW_LOSS = True, 0.0, False
    Config.DIRTY_SELF_COND_PROB = 0.5
    return seen["fresh"], seen["keep"]


def test_share_floor_per_level_and_soft_boundary_share():
    """SHARE_TOTAL_FLOOR may be a list (one entry per level). SOFT_BOUNDARY_SHARE s: the next unit's
    tokens are shared 1 : s between their own window and the previous one, every token's shares
    still sum to one, and None keeps the old shares exactly."""
    share_old, pos, starts, L, T = _splitter_shares(0.0)
    share_list0, _, _, _, _ = _splitter_shares([0.01, 0.0, 0.01])          # level 1 (the one tested): no floor
    share_list1, _, _, _, _ = _splitter_shares([0.0, 0.01, 0.0])           # level 1: floor
    share_new, _, _, _, _ = _splitter_shares(0.01)
    assert torch.equal(share_list0, share_old) and torch.equal(share_list1, share_new)
    s_ = 0.05
    Config.SOFT_BOUNDARY_SHARE = [None, s_, None]
    share_soft, pos2, starts2, _, _ = _splitter_shares(0.01)
    Config.SOFT_BOUNDARY_SHARE = None
    assert torch.equal(pos2, pos)
    rel = pos - starts.view(-1, 1)                                         # offset inside the window
    last = int(starts.max())
    assert last >= 8
    unit = (pos >= last) & (pos < last + 4)                                # the last started unit: three windows reach it
    own, nxt, nxt2 = unit & (rel < 4), unit & (rel >= 4) & (rel < 8), unit & (rel >= 8) & (rel < 12)
    z = 1 + s_ + s_ ** 2
    for mask, want in ((own, 1 / z), (nxt, s_ / z), (nxt2, s_ ** 2 / z)):
        got = share_soft[mask]
        assert got.numel() == 4 and float((got - want).abs().max()) < 2e-3, (got.tolist(), want)
    assert float(share_new[nxt].max()) < 2e-4                              # without it: the old clamp, 1e-4
    tot = torch.zeros(T).index_add_(0, pos.reshape(-1).clamp(max=T - 1), share_soft.reshape(-1))
    assert float((tot[:last + 4] - 1).abs().max()) < 1e-5                  # every token with a window of its own: shares sum to one
    print(f"shares: floor per level works; soft boundary {s_}: own window {1 / z:.3f}, the previous one {s_ / z:.3f}, the one before {s_ ** 2 / z:.4f}; sums stay 1")


def test_missed_boundary_sets_share_and_label_together():
    """MISSED_BOUNDARY s: the ownership shares and the decoding module's existence label are built
    from the same existence, 1 on the unit, s behind one certain boundary, s^2 behind two. Shares
    still sum to one; off, nothing changes; past the text the label still falls to the floor."""
    share_off, pos, starts, L, T = _splitter_shares(0.01)
    s_ = 0.01
    Config.MISSED_BOUNDARY = [None, s_, None]
    try:
        share_on, pos2, starts2, _, _ = _splitter_shares(0.01)
        m = _model()
        layer, sp = m.layers[1], m.layers[1].segment_splitter
        # one window: its start, a certain boundary at 4 and at 8, then the text ends at 10
        probs = torch.full((1, L), Config.EPS)
        probs[0, [0, 4, 8]] = 1 - Config.EPS
        real = torch.zeros(1, L)
        real[0, :10] = 1
        probs = torch.where(real > 0.5, probs, torch.full_like(probs, 1 - 1e-6))
        label = layer.bos_probs_to_inferred_real_position(sp.missed_boundary_probs(probs, real))[0]
        reading = layer.bos_probs_to_inferred_real_position(probs)[0]          # what the Compressor gets: unchanged
    finally:
        Config.MISSED_BOUNDARY = None
    same = _model().layers[1].segment_splitter.missed_boundary_probs(probs, real)
    assert same is probs                                                   # off: the very same tensor
    assert torch.equal(pos2, pos)
    rel = pos - starts.view(-1, 1)
    last = int(starts.max())
    unit = (pos >= last) & (pos < last + 4)
    own, nxt, nxt2 = unit & (rel < 4), unit & (rel >= 4) & (rel < 8), unit & (rel >= 8) & (rel < 12)
    z = 1 + s_ + s_ ** 2
    for mask, want in ((own, 1 / z), (nxt, s_ / z), (nxt2, s_ ** 2 / z)):
        got = share_on[mask]
        assert got.numel() == 4 and float((got - want).abs().max()) < 1e-4, (got.tolist(), want)
    assert float(share_off[nxt].max()) < 2e-4
    tot = torch.zeros(T).index_add_(0, pos.reshape(-1).clamp(max=T - 1), share_on.reshape(-1))
    assert float((tot[:last + 4] - 1).abs().max()) < 1e-5                  # every token's shares sum to one
    assert float((label[:4] - 1).abs().max()) < 1e-5                       # on the unit
    assert float((label[4:8] - s_).abs().max()) < 1e-5                     # behind one boundary: s
    assert float((label[8:10] - s_ ** 2).abs().max()) < 1e-6               # behind two: s^2
    assert float(label[10:].max()) < 1e-6 * s_ ** 2 * 1.5 + Config.EPS     # past the text: gone
    assert float(reading[4:8].max()) < 1e-6                                # the Compressor's existence is the Splitter's own
    print(f"missed boundary {s_}: shares 1 : s : s^2 (own {1 / z:.4f}, previous {s_ / z:.4f}), label 1 / {float(label[5]):.4f} / "
          f"{float(label[9]):.6f}, past the text {float(label[11]):.1e}; reading unchanged; sums stay 1")


def test_self_condition_is_drawn_independently_of_the_centre():
    fresh, keep = _merged_pass_rows(None)
    assert torch.equal(keep, ~fresh), "None keeps the old coupling"
    combos = set()
    for seed in range(5, 9):
        fresh, keep = _merged_pass_rows(0.5, seed)
        combos |= {(bool(f), bool(k)) for f, k in zip(fresh.tolist(), keep.tolist())}
    assert combos == {(True, True), (True, False), (False, True), (False, False)}, combos
    print("merged pass: states centred on the true code and on the estimate both occur with and without the self-condition")


def test_boundary_head_reads_the_draft_where_switched_on():
    m = _model()
    layer = m.layers[1]
    torch.manual_seed(0)
    z = F.normalize(torch.randn(3, 4 * 128), dim=-1).view(3, 4, 128) * layer.upwards_norm
    calls = []
    orig = layer.compute_bos_probability
    layer.compute_bos_probability = lambda v: (calls.append(v), orig(v))[1]
    Config.BOUNDARY_HEAD_READS_DRAFT = [False, True, False]
    den, e_on = layer.compressed_to_denoised(z, torch.zeros(3))
    draft, head_in = calls[0], calls[1]
    assert torch.allclose(head_in, den + draft, atol=1e-6)
    calls.clear()
    Config.BOUNDARY_HEAD_READS_DRAFT = None
    den2, e_off = layer.compressed_to_denoised(z, torch.zeros(3))
    assert torch.allclose(calls[1], den2, atol=1e-6) and torch.allclose(den, den2, atol=1e-6)
    assert not torch.allclose(e_on, e_off)
    # generation reports the existence the decode itself computed
    Config.BOUNDARY_HEAD_READS_DRAFT = [False, True, False]
    layer.compute_bos_probability = orig
    _, _, e_gen = layer.generate(fixed_compressed_vectors=z.view(3, -1), noise_level=torch.zeros(3),
                                 treat_as_noisy=True, num_diffusion_steps=0)
    Config.BOUNDARY_HEAD_READS_DRAFT = None
    assert torch.allclose(e_gen, e_on, atol=1e-6)
    print("boundary head: reads output + draft where switched on, the output alone elsewhere; generate() reports the same existence")


class _Detached(torch.nn.Module):
    """A stack that reads detached inputs."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x, existence):
        return self.inner(x.detach(), existence.detach())


def test_existence_loss_reaches_the_draft_through_the_head():
    m = _model()
    layer = m.layers[1]
    torch.manual_seed(0)
    z = F.normalize(torch.randn(3, 4 * 128), dim=-1).view(3, 4, 128) * layer.upwards_norm

    def head_grad(switch):
        Config.BOUNDARY_HEAD_READS_DRAFT = switch
        layer.zero_grad(set_to_none=True)
        # cut the path through the Denoiser: only the head's own input can carry the gradient
        orig = layer.denoiser
        layer.denoiser = _Detached(orig)
        _, e = layer.compressed_to_denoised(z, torch.zeros(3))
        e.log().sum().backward()
        layer.denoiser = orig
        Config.BOUNDARY_HEAD_READS_DRAFT = None
        return sum(float(p.grad.norm()) for p in layer.decompressor.parameters() if p.grad is not None)

    assert head_grad(None) == 0.0
    assert head_grad([False, True, False]) > 0.0
    print("boundary head: with the switch the existence loss trains the draft directly")


def test_sampler_self_condition_switch():
    m = _model()
    layer = m.layers[1]
    seen = []
    orig = layer.compressed_to_denoised

    def spy(x, t, self_cond=None, self_cond_keep=None):
        seen.append(self_cond is not None)
        return orig(x, t, self_cond=self_cond, self_cond_keep=self_cond_keep)
    layer.compressed_to_denoised = spy
    Config.SAMPLER = ["ode", "renoise", "renoise"]

    def run(**kw):
        seen.clear()
        torch.manual_seed(0)
        layer.generate(batch_size=2, num_diffusion_steps=4, **kw)
        return list(seen)

    assert run() == [False, True, True, True, False]            # null at the first step and at the final decode
    assert run(use_self_cond=False) == [False] * 5
    Config.SAMPLE_SELF_COND = [True, False, True]
    assert run() == [False] * 5 and run(use_self_cond=True) == [False, True, True, True, False]
    Config.SAMPLE_SELF_COND = None
    print("sampler: SAMPLE_SELF_COND / use_self_cond switch the self-condition off at every step")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
