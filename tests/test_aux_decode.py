"""CPU tests for the auxiliary decoder rows (Config.AUX_DECODE_SHARE).

1. The first-tie geometry: the drawn base never passes the point that is as near other content.
2. The local edits: one item changes, at most one level down.
3. The rows' reconstruction and gate score against the pools of the ordinary passes.
4. End to end on a small three-level model: with the rows on, every other loss value, loss/progress
   and every later random draw are exactly as with them off; the rows' gradient reaches this level's
   decode and nothing else; the terms are extras; every level has rows, the top one too.

Run: python tests/test_aux_decode.py   (or with pytest)
"""
import math
import os
import sys
import types
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F

import test_swiglu_normuon  # noqa: F401  (stands in for tensorboard where it is not installed)
from configs.default_config import Config
from models.edit_negatives import build_edit_source, local_edit_codes
from test_edit_negatives import _TraceLayer, _positions


def _unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(*shape, generator=g, dtype=torch.float64), dim=-1)


def _angle(a, b):
    return torch.acos((a * b).sum(-1).clamp(-1, 1))


def test_first_tie_is_half_way_to_the_edit_and_earlier_when_other_content_is_nearer():
    from models.zonkey_layer import ZonkeyLayer
    tie_base = ZonkeyLayer._aux_first_tie_base
    n, dim = 64, 24
    code, edit = _unit(n, dim, seed=1), _unit(n, dim, seed=2)
    edit = F.normalize(code + 0.2 * edit, dim=-1)                     # an edit a few degrees away
    own = torch.arange(n)
    # no other content: the tie is half the angle to the edit, the draw stays inside it
    empty_pool, empty_ids = torch.zeros(3, dim, dtype=torch.float64), torch.full((3,), -1)
    torch.manual_seed(0)
    point, move, tie, tie_edit, valid, third = tie_base(code, edit, own, empty_pool, empty_ids)
    assert valid.all() and not third.any()
    assert torch.allclose(tie, _angle(code, edit) / 2, atol=1e-9) and torch.allclose(tie, tie_edit)
    assert (move >= 0).all() and (move < tie).all()
    assert torch.allclose(_angle(code, point), move, atol=1e-7), "the point is `move` radians from the code"
    assert ((point * code).sum(-1) > (point * edit).sum(-1)).all(), "the code stays nearer than the edit"
    # the draw is uniform on (0, tie): mean near one half
    assert abs(float((move / tie).mean()) - 0.5) < 0.12
    # other content on the way: the tie is where the point is as near it as the code
    tangent = F.normalize(edit - (code * edit).sum(-1, keepdim=True) * code, dim=-1)
    near = torch.cos(_angle(code, edit) * 0.4)[:, None] * code + torch.sin(_angle(code, edit) * 0.4)[:, None] * tangent
    near = F.normalize(near + 0.02 * _unit(n, dim, seed=3), dim=-1)   # close to the arc, not on it
    pool = torch.cat([near, code, _unit(5, dim, seed=4)])             # each row's rival, every code, far codes
    pool_ids = torch.cat([own + 1000, own, torch.arange(5) + 5000])
    torch.manual_seed(0)
    point, move, tie, tie_edit, valid, third = tie_base(code, edit, own, pool, pool_ids)
    assert valid.all() and third.all() and (tie < tie_edit).all()
    at_tie = torch.cos(tie)[:, None] * code + torch.sin(tie)[:, None] * tangent
    rival = (at_tie @ pool.t()).masked_fill(pool_ids[None, :] == own[:, None], -2.0).amax(-1)
    assert torch.allclose((at_tie * code).sum(-1), rival, atol=1e-7), "at the tie the nearest other content is as near as the code"
    others = (point @ pool.t()).masked_fill(pool_ids[None, :] == own[:, None], -2.0).amax(-1)
    assert ((point * code).sum(-1) >= others - 1e-12).all(), "before the tie the code is the nearest content known"
    # same content, content behind the code and empty slots never limit the move
    behind = F.normalize(code - 0.3 * tangent, dim=-1)
    torch.manual_seed(0)
    _, _, tie_b, _, valid_b, third_b = tie_base(code, edit, own, torch.cat([behind, near]),
                                                 torch.cat([own + 1000, own]))
    assert valid_b.all() and not third_b.any() and torch.allclose(tie_b, _angle(code, edit) / 2, atol=1e-9)
    # no room: other content at the code itself, or an edit that changes nothing
    torch.manual_seed(0)
    _, _, _, _, valid_c, _ = tie_base(code, edit, own, torch.cat([code, code + 0.0]), torch.cat([own + 1000, own]))
    assert not valid_c.any()
    torch.manual_seed(0)
    _, _, _, _, valid_d, _ = tie_base(code, code.clone(), own, empty_pool, empty_ids)
    assert not valid_d.any()
    print("first tie: half the angle to the edit, earlier when other content is nearer; never past it")


def test_first_tie_is_placed_exactly_for_near_content_from_float32_codes():
    """A float32 matmul may run in TF32 on the GPU (ten bits of mantissa), and 1 - cos of a
    competitor one degree away is 1.5e-4: the geometry is done in float64 whatever comes in."""
    from models.zonkey_layer import ZonkeyLayer
    dim = 512
    e1, e2 = torch.zeros(dim), torch.zeros(dim)
    e1[0], e2[1] = 1.0, 1.0
    rad = math.pi / 180.0

    def on_arc(degrees):
        return (math.cos(degrees * rad) * e1 + math.sin(degrees * rad) * e2).float()

    code, edit = e1.float()[None], on_arc(4.0)[None]
    for rival_deg, expect in ((1.3, 0.65), (0.2, 0.1), (0.02, 0.01)):
        pool, pool_ids = torch.stack([on_arc(rival_deg), e1.float()]), torch.tensor([7, 0])
        torch.manual_seed(0)
        point, move, tie, tie_edit, valid, third = ZonkeyLayer._aux_first_tie_base(code, edit, torch.tensor([0]), pool, pool_ids)
        assert point.dtype == torch.float32 and bool(valid) and bool(third)
        assert abs(float(tie) / rad - expect) < 1e-4 * max(1.0, expect / 0.01), (rival_deg, float(tie) / rad)
        assert abs(float(tie_edit) / rad - 2.0) < 1e-4
        assert float(move) < float(tie)
    print("first tie: 0.65 / 0.1 / 0.01 degrees for other content 1.3 / 0.2 / 0.02 degrees away, from float32 codes")


def _three_levels():
    """8 units of 4 bytes, 4 units of 2 children above them, 2 units of 2 children above those: one
    document, every window owns all of its items, every code keeps every byte (_TraceLayer)."""
    leaf = _TraceLayer()
    ids = torch.arange(65, 97).reshape(8, 4)
    windows0 = F.one_hot(ids - 64, 40).float()
    starts0 = torch.zeros(8, dtype=torch.long)
    src0 = build_edit_source(leaf, windows0, torch.ones(8, 4), torch.ones(8, 4), starts0, starts0 + 4,
                             ids, None, _positions(torch.zeros(8, dtype=torch.long), torch.arange(8) * 4, 4),
                             torch.tensor([8]))
    mid = _TraceLayer(leaf)
    windows1 = windows0.reshape(4, 2, -1)
    starts1 = torch.zeros(4, dtype=torch.long)
    src1 = build_edit_source(mid, windows1, torch.ones(4, 2), torch.ones(4, 2), starts1, starts1 + 2,
                             None, torch.arange(100, 108)[None, :],
                             _positions(torch.zeros(4, dtype=torch.long), torch.arange(4) * 2, 2),
                             torch.tensor([4]), lower_source=src0)
    top = _TraceLayer(mid)
    windows2 = windows0.reshape(2, 2, -1)
    starts2 = torch.zeros(2, dtype=torch.long)
    src2 = build_edit_source(top, windows2, torch.ones(2, 2), torch.ones(2, 2), starts2, starts2 + 2,
                             None, torch.arange(200, 204)[None, :],
                             _positions(torch.zeros(2, dtype=torch.long), torch.arange(2) * 2, 2),
                             torch.tensor([2]), lower_source=src1)
    return ids, (leaf, src0), (mid, src1), (top, src2)


@patch.object(Config, "MAX_DOC_LENGTHS", [64, 8, 4, 2])
@patch.object(Config, "TEXT_ENCODING", "utf8")
def test_local_edits_change_one_item_at_most_one_level_down():
    torch.manual_seed(5)
    ids, (leaf, src0), (mid, src1), (top, src2) = _three_levels()
    units = ids.tolist()

    def read(codes):
        return codes.reshape(codes.shape[0], -1, 40).argmax(-1) + 64

    # level 0: one byte, whatever the kind
    rows = torch.arange(8)
    codes, valid = local_edit_codes(leaf, src0, rows, torch.tensor([True, False] * 4))
    assert valid.all() and torch.allclose(codes.norm(dim=-1), torch.ones(8))
    assert ((read(codes) != ids).sum(-1) == 1).all()
    # level 1: a fine edit is one byte of one child; a whole edit is one child, another real unit
    rows = torch.arange(4)
    truth1 = ids.reshape(4, 8)
    for _ in range(6):
        fine, ok_f = local_edit_codes(mid, src1, rows, torch.ones(4, dtype=torch.bool))
        whole, ok_w = local_edit_codes(mid, src1, rows, torch.zeros(4, dtype=torch.bool))
        assert ok_f.all() and ok_w.all()
        assert ((read(fine) != truth1).sum(-1) == 1).all()
        changed = (read(whole) != truth1).reshape(4, 2, 4)
        assert (changed.any(-1).sum(-1) == 1).all(), "exactly one child differs"
        for w in range(4):
            child = int(changed[w].any(-1).float().argmax())
            assert read(whole)[w].reshape(2, 4)[child].tolist() in units
    # level 2: a fine edit replaces ONE level-0 unit inside one level-1 child by another real unit,
    # nothing deeper; a whole edit replaces one level-1 child by another real one
    rows = torch.arange(2)
    truth2 = ids.reshape(2, 16)
    pairs = [ids.reshape(4, 8)[i].tolist() for i in range(4)]
    seen_more_than_one_byte = False
    for _ in range(8):
        fine, ok_f = local_edit_codes(top, src2, rows, torch.ones(2, dtype=torch.bool))
        whole, ok_w = local_edit_codes(top, src2, rows, torch.zeros(2, dtype=torch.bool))
        assert ok_f.all() and ok_w.all()
        got = read(fine)
        changed = (got != truth2).reshape(2, 4, 4)                    # [unit, level-0 unit, byte]
        assert (changed.any(-1).sum(-1) == 1).all(), "the change stays inside one level-0 unit"
        for w in range(2):
            u = int(changed[w].any(-1).float().argmax())
            assert got[w].reshape(4, 4)[u].tolist() in units, "that unit is another real unit, whole"
        seen_more_than_one_byte |= bool((changed.sum((-1, -2)) > 1).any())
        changed_w = (read(whole) != truth2).reshape(2, 2, 8)
        assert (changed_w.any(-1).sum(-1) == 1).all()
        for w in range(2):
            child = int(changed_w[w].any(-1).float().argmax())
            assert read(whole)[w].reshape(2, 8)[child].tolist() in pairs
    assert seen_more_than_one_byte, "a level-2 fine edit is a unit, not a byte"
    print("local edits: one byte at level 0; one byte of a child or one child at level 1; one unit of a child or one child at level 2")


def test_child_loss_uses_the_reference_pool_of_the_reconstruction_loss():
    from losses.reconstruction import calculate_reconstruction_loss
    from models.zonkey_layer import ZonkeyLayer
    keep = Config.DIRECT_COSINE_WEIGHT, Config.REGRESSION_T_POWER
    try:
        Config.DIRECT_COSINE_WEIGHT, Config.REGRESSION_T_POWER = 0.5, 4.0
        torch.manual_seed(3)
        B, L, D = 7, 5, 16
        pred = torch.randn(B, L, D, dtype=torch.float64)
        target = torch.randn(B, L, D, dtype=torch.float64)
        real = (torch.rand(B, L) > 0.2).double()
        share = real * torch.rand(B, L, dtype=torch.float64)
        fakes = torch.randn(3, D, dtype=torch.float64)
        noise = torch.rand(B, dtype=torch.float64)
        source_ids = torch.arange(B * L).reshape(B, L)
        torch.manual_seed(11)
        ordinary, _ = calculate_reconstruction_loss(pred, real, target, share, num_negatives=9, fake_negatives=fakes,
                                                    noise_level=noise, regression_power=4.0, source_ids=source_ids)
        # all rows: the same draw of negatives, the same value
        torch.manual_seed(11)
        ce, cos = ZonkeyLayer._aux_child_ce(None, pred, torch.arange(B), target, real, source_ids, fakes, None, noise,
                                            num_negatives=9)
        assert torch.allclose((ce * share).sum() / (share.sum() + Config.EPS), ordinary, atol=1e-12)
        assert torch.allclose(cos, F.cosine_similarity(pred, target, dim=-1), atol=1e-12)
        # a few rows: their negatives still come from every window's children
        rows = torch.tensor([5, 1])
        seen = {}
        real_multinomial = torch.multinomial

        def spy(probs, *a, **k):
            seen["support"] = int((probs > 0).sum())
            return real_multinomial(probs, *a, **k)

        with patch("torch.multinomial", side_effect=spy):
            ce2, _ = ZonkeyLayer._aux_child_ce(None, pred[rows], rows, target, real, source_ids, None, None, noise[rows],
                                               num_negatives=9)
        assert ce2.shape == (2, L) and seen["support"] == int((real > 0).sum())
    finally:
        Config.DIRECT_COSINE_WEIGHT, Config.REGRESSION_T_POWER = keep
    print("child loss: equals the reconstruction loss on all rows; a few rows keep the full pool of negatives")


def test_row_gate_equals_the_ordinary_gate():
    from models.zonkey_layer import ZonkeyLayer
    keep = Config.IDENTIFIABILITY_POOL
    try:
        layer = types.SimpleNamespace(level=0)
        n = 12
        codes = _unit(n, 20, seed=7).float()
        estimate = F.normalize(codes + 0.3 * _unit(n, 20, seed=8).float(), dim=-1)
        ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 3, 9, 10, -1])       # windows 3 and 8 hold the same text
        Config.IDENTIFIABILITY_POOL = None                                # the whole batch
        ordinary = ZonkeyLayer._identifiability(layer, estimate, codes, ids)
        rows = torch.arange(n)
        assert torch.allclose(ZonkeyLayer._identifiability_rows(layer, estimate, rows, codes, ids), ordinary, atol=1e-6)
        some = torch.tensor([8, 2, 11])
        assert torch.allclose(ZonkeyLayer._identifiability_rows(layer, estimate[some], some, codes, ids), ordinary[some], atol=1e-6)
        # a drawn pool: one row scores against pool - 1 others, not against itself alone
        Config.IDENTIFIABILITY_POOL = [5]
        torch.manual_seed(2)
        one = ZonkeyLayer._identifiability_rows(layer, estimate[:1] * 0 + codes[4:5], torch.tensor([0]), codes, ids)
        assert float(one) < 0.9, "an estimate that points at another window's code is not identifiable"
    finally:
        Config.IDENTIFIABILITY_POOL = keep
    print("row gate: the ordinary gate's value on any subset of rows, against the full pool")


def test_interface_parent_term_weights_every_slot_once():
    """Two identical slots with weights 1 and 0.01: their gradients are 100 to 1, in the sequence
    and in the extent term, although both fit under the cap (drawn by weight without replacement
    they would count the same)."""
    from test_parent_time_token import _keep, _restore
    saved = _keep()
    try:
        model, _ = _model_and_batch(None, False)
        layer = model.layers[1]
        child_dim = Config.COMPRESSION_VECTORS[0] * Config.D_MODEL[0]
        torch.manual_seed(4)
        one = F.normalize(torch.randn(1, 1, child_dim), dim=-1) * layer.dim_norm
        target = one.repeat(2, 1, 1)
        nudge = 0.05 * layer.dim_norm * F.normalize(torch.randn(1, 1, child_dim), dim=-1)
        predicted = (target + nudge).clone().requires_grad_(True)
        bank = F.normalize(torch.cat([one.reshape(1, -1), torch.randn(6, child_dim)]), dim=-1)
        bank_ids = torch.arange(7)
        target_ids = torch.zeros(2, 1, dtype=torch.long)
        weights = torch.tensor([[1.0], [0.01]])
        noisy = torch.tensor([False, True])
        content = torch.ones(2, 1)
        sequence, extent, slots, metrics = layer._aux_interface_parent(predicted, target, weights, content, bank, bank_ids, target_ids, noisy)
        assert float(slots) == 2.0
        for term in (sequence, extent):
            g, = torch.autograd.grad(term, predicted, retain_graph=True)
            norms = g.reshape(2, -1).norm(dim=-1)
            assert float(norms[1]) > 0 and abs(float(norms[0] / norms[1]) - 100.0) < 1e-2, norms
        # the level below is frozen: the terms reach the predicted children only
        params = [q for q in model.layers[0].parameters() if q.requires_grad]
        assert all(g is None for g in torch.autograd.grad(sequence + extent, params, allow_unused=True))
        assert "metric_aux_zero_interface_p" in metrics and "metric_aux_noisy_interface_p" in metrics
        # a slot without weight is no candidate
        _, _, slots0, _ = layer._aux_interface_parent(predicted, target, torch.tensor([[1.0], [0.0]]), content, bank, bank_ids, target_ids, noisy)
        assert float(slots0) == 1.0
        # nor is a slot without a window of the level below (no reference content)
        _, _, slots1, _ = layer._aux_interface_parent(predicted, target, weights, torch.tensor([[1.0], [0.0]]), bank, bank_ids, target_ids, noisy)
        assert float(slots1) == 1.0
    finally:
        _restore(saved)
    print("interface parent term: a slot gated at 0.01 weighs one hundredth, in the sequence and in the extent term")


def test_interface_parent_term_above_its_budget_and_its_readings():
    """More slots than INTERFACE_CONSISTENCY_SAMPLES: drawn by weight with replacement, every draw
    standing for total weight / number of slots, which estimates the same weighted mean (equal
    slots: the same value whatever is drawn). The readings are weighted as the loss is."""
    from test_parent_time_token import _keep, _restore
    saved = _keep()
    try:
        model, _ = _model_and_batch(None, False)
        layer = model.layers[1]
        child_dim = Config.COMPRESSION_VECTORS[0] * Config.D_MODEL[0]
        torch.manual_seed(4)
        one = F.normalize(torch.randn(1, 1, child_dim), dim=-1) * layer.dim_norm
        nudge = 0.05 * layer.dim_norm * F.normalize(torch.randn(1, 1, child_dim), dim=-1)
        bank = F.normalize(torch.cat([one.reshape(1, -1), torch.randn(6, child_dim)]), dim=-1)
        bank_ids = torch.arange(7)
        count = 12
        target = one.repeat(count, 1, 1)
        predicted = (target + nudge).clone().requires_grad_(True)
        target_ids = torch.zeros(count, 1, dtype=torch.long)
        weights = torch.rand(count, 1) + 0.05
        noisy = torch.zeros(count, dtype=torch.bool)
        Config.INTERFACE_CONSISTENCY_SAMPLES = 64
        content = torch.ones(count, 1)
        exact = layer._aux_interface_parent(predicted, target, weights, content, bank, bank_ids, target_ids, noisy)
        assert float(exact[0]) > 0 and float(exact[2]) == count
        Config.INTERFACE_CONSISTENCY_SAMPLES = 4
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            drawn = layer._aux_interface_parent(predicted, target, weights, content, bank, bank_ids, target_ids, noisy)
            assert float(drawn[2]) == count
            for a, b in zip(drawn[:2], exact[:2]):
                assert torch.allclose(a, b, rtol=1e-4, atol=1e-10), (float(a), float(b))
        # the draws follow the weights: nearly all of the weight on one slot, nearly all of the gradient there
        heavy = torch.full((count, 1), 1e-6)
        heavy[3] = 1.0
        torch.manual_seed(0)
        sequence = layer._aux_interface_parent(predicted, target, heavy, content, bank, bank_ids, target_ids, noisy)[0]
        g, = torch.autograd.grad(sequence, predicted)
        norms = g.reshape(count, -1).norm(dim=-1)
        assert float(norms[3]) > 0 and float(norms.sum() - norms[3]) < 1e-3 * float(norms[3]), norms
        # readings: a right slot of weight 1 and a wrong one of weight 0.01 read 1 / 1.01, not one half
        Config.INTERFACE_CONSISTENCY_SAMPLES = 64
        wrong = (bank[1] * layer.dim_norm).reshape(1, 1, -1)
        two_predicted = torch.cat([one, wrong]).clone().requires_grad_(True)
        metrics = layer._aux_interface_parent(two_predicted, one.repeat(2, 1, 1), torch.tensor([[1.0], [0.01]]), torch.ones(2, 1),
                                              bank, bank_ids, torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, dtype=torch.bool))[3]
        assert abs(float(metrics["metric_aux_zero_interface_right_pick"]) - 1.0 / 1.01) < 1e-5
        assert float(metrics["metric_aux_zero_interface_p"]) > 0.9
    finally:
        _restore(saved)
    print("interface parent term above its budget: the same weighted mean, drawn by weight; readings weighted as the loss")


def _mock_reader(lower, lengths):
    """A stand-in for the decode of the level below: the sequence is one fixed linear read-out of
    the code, the same at every position and blind to the code's first coordinate; the extent is
    lengths[0] items where that coordinate is positive and lengths[1] where it is not."""
    probe = torch.zeros(1, Config.COMPRESSION_VECTORS[lower.level], Config.D_MODEL[lower.level])
    probe[0, 0, 1] = lower.upwards_norm
    with torch.no_grad():
        sequence, _ = type(lower).compressed_to_denoised(lower, probe, torch.zeros(1), self_cond=None)
    length, width = sequence.shape[1], sequence.shape[2]
    assert max(lengths) * lower.k <= length
    read = torch.randn(probe.numel() - 1, width, generator=torch.Generator().manual_seed(11))

    def decode(x, t, self_cond=None, **kwargs):
        flat = x.reshape(x.shape[0], -1).float()
        out = (flat[:, 1:] @ read).unsqueeze(1).expand(-1, length, -1)
        items = torch.where(flat[:, 0] > 0, lengths[0], lengths[1]) * lower.k
        return out, (torch.arange(length)[None, :] < items[:, None]).float()
    return decode


def _check_budget_keeps_the_expected_loss(level):
    """Children of different lengths whose weights go with their length (short ones heavy, long
    ones light): the term's expected value is the same whatever the slot budget. Divided by the
    content of the drawn children it was 2.4 times the scored value in this case."""
    from test_parent_time_token import _keep, _restore
    saved = _keep()
    try:
        model, _ = _model_and_batch(None, False)
        layer, lower = model.layers[level], model.layers[level - 1]
        lower.compressed_to_denoised = _mock_reader(lower, (1, 4))      # this instance only
        child_dim = Config.COMPRESSION_VECTORS[level - 1] * Config.D_MODEL[level - 1]
        torch.manual_seed(4)
        rest = torch.randn(child_dim)
        rest[0] = 0.0
        rest = F.normalize(rest, dim=-1) * math.sqrt(1.0 - 0.09)
        short, long = rest.clone(), rest.clone()
        short[0], long[0] = 0.3, -0.3
        nudge = torch.randn(child_dim)
        nudge[0] = 0.0
        nudge = 0.05 * F.normalize(nudge, dim=-1)
        count = 64
        is_short = torch.arange(count) % 2 == 0
        target = (torch.where(is_short[:, None], short[None, :], long[None, :]) * layer.dim_norm)[:, None, :]
        predicted = (target + nudge * layer.dim_norm).clone().requires_grad_(True)
        bank = F.normalize(torch.stack([short, long] + [torch.randn(child_dim) for _ in range(5)]), dim=-1)
        bank_ids = torch.arange(7)
        target_ids = torch.where(is_short, 0, 1)[:, None]
        weights = torch.where(is_short, 1.0, 0.01)[:, None]
        content = torch.where(is_short, 1.0, 4.0)[:, None]              # the reference content of each child
        noisy = torch.zeros(count, dtype=torch.bool)
        if level > 1:       # the vocabulary of the interface's CE above level 1: codes of the level two below
            grand_dim = Config.COMPRESSION_VECTORS[level - 2] * Config.D_MODEL[level - 2]
            lower._last_doc_codes, lower._last_doc_ids = torch.randn(12, grand_dim), torch.arange(12)

        def term():
            return layer._aux_interface_parent(predicted, target, weights, content, bank, bank_ids, target_ids, noisy)

        Config.INTERFACE_CONSISTENCY_SAMPLES = 10000
        exact, _, slots, metrics = term()
        exact = float(exact)
        assert exact > 0 and float(slots) == count
        assert abs(float(metrics["metric_aux_interface_content_ratio"]) - 1.0) < 1e-5      # the mock reads the reference content
        assert float(metrics["metric_aux_interface_content_gap"]) < 1e-5
        # by hand: sum over the children of weight * p * (content-weighted CE), over the reference content of all
        g, = torch.autograd.grad(term()[0], predicted)
        norms = g.reshape(count, -1).norm(dim=-1)
        assert abs(float(norms[is_short].mean() / norms[~is_short].mean()) - 100.0 / 4.0) < 0.5, "weight 100:1, content 1:4"
        for cap in (8, 32):
            Config.INTERFACE_CONSISTENCY_SAMPLES = cap
            values, ratios = [], []
            for seed in range(200):
                torch.manual_seed(1000 + seed)
                value, _, slots, metrics = term()
                values.append(float(value))
                ratios.append(float(metrics["metric_aux_interface_content_ratio"]))
                assert float(slots) == count
            mean = sum(values) / len(values)
            assert abs(mean / exact - 1.0) < 0.03, (level, cap, mean, exact)
            # the drawn children are the short ones: their content is 0.41 of the average child's,
            # which is the factor the fixed denominator puts back
            assert abs(sum(ratios) / len(ratios) - (1.0 + 0.04) / 1.01 / 2.5) < 0.01, sum(ratios) / len(ratios)
        # equal weights: the same law
        weights = torch.ones(count, 1)
        Config.INTERFACE_CONSISTENCY_SAMPLES = 10000
        exact = float(term()[0])
        Config.INTERFACE_CONSISTENCY_SAMPLES = 16
        values = []
        for seed in range(200):
            torch.manual_seed(2000 + seed)
            values.append(float(term()[0]))
        assert abs(sum(values) / len(values) / exact - 1.0) < 0.03, (level, sum(values) / len(values), exact)
    finally:
        _restore(saved)


def test_interface_term_budget_keeps_the_expected_loss_for_children_of_different_lengths():
    _check_budget_keeps_the_expected_loss(1)
    print("interface parent term, level 1 (reads through level 0): the expected value does not depend on the slot budget")
    _check_budget_keeps_the_expected_loss(2)
    print("interface parent term, level 2 (reads through level 1): the same")


def _model_and_batch(share, edits, interface=False, scope=None):
    from test_parent_time_token import _batch, _small_l3_config
    from models.zonkey import Zonkey
    _small_l3_config()
    Config.USE_GRADIENT_CHECKPOINTING = scope is not None         # read when the model is built
    if scope is not None:
        Config.GRADIENT_CHECKPOINT_SCOPE = scope
    Config.PARENT_TIME_TOKEN = False
    Config.TERMINAL_INTERFACE_WEIGHT = [0., 1., 1.]
    Config.TERMINAL_LOWER_SHARE_WEIGHT = True
    Config.DIRTY_EDIT_NEGATIVES = Config.CLEAN_EDIT_NEGATIVES = edits
    Config.EDIT_NEGATIVES_LIMIT, Config.EDIT_NEGATIVES_K = 8, 2
    Config.EXISTENCE_PER_LAYER = True
    Config.AUX_DECODE_SHARE = share
    Config.AUX_DECODE_INTERFACE = interface
    torch.manual_seed(13)
    return Zonkey().train(), _batch(4)


def _forward(model, batch, share, seed=173):
    Config.AUX_DECODE_SHARE = share
    torch.manual_seed(seed)
    _, losses = model(batch)
    return losses, torch.get_rng_state().clone()


def _check_end_to_end(edits, interface=False):
    from test_parent_time_token import _keep, _restore
    from models.zonkey import aggregate_leveled_losses, aggregate_progress, ENCODE_PARAM_FRAGMENTS
    saved = _keep()
    try:
        model, batch = _model_and_batch(None, edits, interface)
        off, rng_off = _forward(model, batch, None)
        assert all(not any(k.startswith(("aux_decode_", "metric_aux_")) for k in level) for level in off)
        assert all(layer._edit_source is None for layer in model.layers)
        on, rng_on = _forward(model, batch, [0.5, 0.5, 0.5])
        # every other value and every later draw exactly as without the rows
        assert torch.equal(rng_on, rng_off), "the main random stream must not notice the rows"
        for l in range(3):
            for name, value in off[l].items():
                if torch.is_tensor(value):
                    assert torch.equal(on[l][name], value), (l, name)
            rows = on[l]["metric_aux_rows"]
            assert rows >= 2, f"level {l} has rows (the top level too)"
            assert 0 < float(on[l]["metric_aux_row_share"]) <= 0.5 + 1e-6
            assert float(on[l]["metric_aux_move_deg"]) < float(on[l]["metric_aux_first_tie_deg"]) <= float(on[l]["metric_aux_edit_deg"]) / 2 + 1e-4
            for name in ("aux_decode_reconstruction_loss", "aux_decode_bos_loss", "aux_decode_layer_bos_loss"):
                assert torch.isfinite(on[l][name]) and on[l][name].requires_grad, (l, name)
            assert ("aux_decode_interface_sequence_loss" in on[l]) == (interface and l > 0)
        assert torch.equal(aggregate_progress(on)[0], aggregate_progress(off)[0]), "loss/progress keeps its definition"
        # extras: every other term keeps its coefficient, the rows are added on top of the level's mean
        total_on, levels_on = aggregate_leveled_losses(on)
        total_off, levels_off = aggregate_leveled_losses(off)
        for l in range(3):
            ordinary = [k for k, v in off[l].items() if torch.is_tensor(v) and not k.startswith("metric_")
                        and k != "avg_bos_prob" and not k.startswith(("ar_", "layer_", "reg_", "dirty_interface_"))]
            extra = sum(v for k, v in on[l].items() if k.startswith("aux_decode_"))
            assert torch.allclose(levels_on[l] - levels_off[l], extra / len(ordinary) * Config.LEVEL_LOSS_WEIGHT[l], atol=1e-6)
        # the rows' gradient: this level's decode side, and nothing else anywhere
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in model.named_parameters() if p.requires_grad]
        for l in range(3):
            extra = sum(v for k, v in on[l].items() if k.startswith("aux_decode_"))
            grads = torch.autograd.grad(extra, params, retain_graph=True, allow_unused=True)
            touched = {n for n, g in zip(names, grads) if g is not None and bool((g != 0).any())}
            assert touched, f"level {l}: the rows train something"
            assert all(n.startswith(f"layers.{l}.") for n in touched), (l, sorted(touched)[:5])
            assert not [n for n in touched if any(f in n for f in ENCODE_PARAM_FRAGMENTS)], "no Compressor or Splitter"
            assert any(".denoiser." in n for n in touched) and any(".decompressor." in n for n in touched)
        # the budget is a share of the level's windows, half of it at label 0 and half noisy
        half, _ = _forward(model, batch, [0.25, 0.25, 0.25])
        for l in range(3):
            windows = round(float(on[l]["metric_aux_rows"]) / float(on[l]["metric_aux_row_share"]))
            for run, share in ((on, 0.5), (half, 0.25)):
                if "metric_aux_rows" in run[l]:
                    assert float(run[l]["metric_aux_rows"]) <= 2 * (int(windows * share) // 2), (l, share)
            assert float(on[l]["metric_aux_rows"]) >= float(half[l].get("metric_aux_rows", 0.0))
    finally:
        _restore(saved)


def test_rows_leave_everything_else_exactly_as_it_was_without_edit_negatives():
    _check_end_to_end(False)
    print("end to end (edit negatives off): other losses, loss/progress and random draws unchanged; decode-only gradient")


def test_rows_leave_everything_else_exactly_as_it_was_with_edit_negatives():
    _check_end_to_end(True)
    print("end to end (edit negatives on): the same, and the negatives are built as before")


def test_the_optional_interface_term_leaves_everything_else_exactly_as_it_was():
    _check_end_to_end(True, interface=True)
    print("end to end (with the optional interface term): the same isolation, the gradient still on this level's decode side only")


def test_no_rows_in_the_sample_prints_and_draws_keyed_by_the_step():
    from test_parent_time_token import _keep, _restore
    saved = _keep()
    try:
        model, batch = _model_and_batch([0.5, 0.5, 0.5], True)
        # the sample prints run the training forward for its codes only: no rows, no work
        for layer in model.layers:
            layer.aux_rows_off = True
        with torch.no_grad():
            torch.manual_seed(1)
            _, quiet = model(batch)
        assert all(not any(k.startswith(("aux_decode_", "metric_aux_")) for k in level) for level in quiet)
        assert all(layer._edit_source is None for layer in model.layers)
        for layer in model.layers:
            layer.aux_rows_off = False
        import inspect
        from models.zonkey import PlZonkey
        assert "aux_rows_off = True" in inspect.getsource(PlZonkey._print_samples)
        # a forward without a gradient that is not a print still returns the rows' terms: a level-wide
        # gradient checkpoint runs the real forward that way first, and its two passes must agree
        with torch.no_grad():
            torch.manual_seed(1)
            _, first_pass = model(batch)
        assert all("aux_decode_reconstruction_loss" in level for level in first_pass)

        def moves(step, seed):
            for layer in model.layers:
                layer.aux_step = step
            torch.manual_seed(seed)
            _, losses = model(batch)
            return [float(level["metric_aux_move_deg"]) for level in losses]

        # the same forward at the same step draws the same rows; another step draws others
        first = moves(200001, 5)
        assert moves(200001, 5) == first
        assert moves(200002, 5) != first
        # both kinds of edit above level 0
        for layer in model.layers:
            layer.aux_step = 200003
        torch.manual_seed(5)
        _, losses = model(batch)
        assert all(k in losses[1] for k in ("metric_aux_edit_deg_fine", "metric_aux_edit_deg_whole"))
        # the interface term is off unless switched on, and the rows' other terms do not notice it
        assert not any(k.startswith("aux_decode_interface_") for level in losses for k in level)
        Config.AUX_DECODE_INTERFACE = True
        torch.manual_seed(5)
        _, with_term = model(batch)
        for l in (1, 2):
            assert "aux_decode_interface_sequence_loss" in with_term[l] and "aux_decode_interface_existence_loss" in with_term[l]
            for name in ("aux_decode_reconstruction_loss", "aux_decode_bos_loss"):
                assert torch.equal(with_term[l][name], losses[l][name]), (l, name)
        assert not any(k.startswith("aux_decode_interface_") for k in with_term[0])
    finally:
        _restore(saved)
    print("rows: none in the sample prints' forward; their draws are a function of the step")


def test_gradients_are_the_same_under_every_gradient_checkpoint_scope():
    """A level-wide gradient checkpoint runs the level's forward again in the backward pass. The
    rows' draws must be the same in both runs, also when no caller sets a step (a counter that
    advanced per call gave a CheckpointError, or a wrong gradient when the shapes happened to
    match). Same weights, batch and seed: the same loss and the same gradient in every scope."""
    for through_estimate in (False, True):
        _check_checkpoint_scopes(through_estimate)


def _check_checkpoint_scopes(through_estimate):
    from test_parent_time_token import _keep, _restore
    from models.zonkey import aggregate_leveled_losses
    saved = _keep()
    try:
        results = {}
        for scope in (None, "stack_layers", "passes", "levels", "all"):
            model, batch = _model_and_batch([0.5, 0.5, 0.5], True, True, scope=scope)
            Config.DIRTY_BACKPROP_THROUGH_ESTIMATE = through_estimate
            assert all(layer.aux_step is None for layer in model.layers)      # nobody set a step
            torch.manual_seed(1)
            _, losses = model(batch)
            assert all("aux_decode_reconstruction_loss" in level for level in losses)
            total, _ = aggregate_leveled_losses(losses)
            model.zero_grad()
            total.backward()
            results[scope] = (float(total), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
        loss, grads = results[None]
        norm = math.sqrt(sum(float(g.double().pow(2).sum()) for g in grads.values()))
        for scope in ("stack_layers", "passes", "levels", "all"):
            other_loss, other = results[scope]
            assert abs(other_loss - loss) < 1e-5 * abs(loss), (scope, other_loss, loss)
            assert set(other) == set(grads), scope
            delta = math.sqrt(sum(float((other[n].double() - grads[n].double()).pow(2).sum()) for n in grads))
            assert delta < 1e-4 * norm, (scope, delta / norm)
    finally:
        _restore(saved)
    print("gradient checkpoint scopes none / stack_layers / passes / levels / all: the same loss and the same gradient with the rows on")


def test_draws_are_keyed_by_the_microbatch_too():
    """Gradient accumulation: the microbatches of one optimizer step share the step, so the key
    also holds the microbatch; each draws its own rows, and the same (step, microbatch) draws
    the same again. The optimizer steps every GRAD_ACCUMULATION_STEPS microbatches since its
    last step, whatever the batch index is."""
    import types
    from test_parent_time_token import _keep, _restore
    from models.zonkey import PlZonkey
    saved = _keep()
    try:
        model, batch = _model_and_batch([0.5, 0.5, 0.5], True)

        def moves(step, micro):
            for layer in model.layers:
                layer.aux_step, layer.aux_micro = step, micro
            torch.manual_seed(5)
            _, losses = model(batch)
            return [float(level["metric_aux_move_deg"]) for level in losses]

        first = moves(200001, 0)
        assert moves(200001, 0) == first
        assert moves(200001, 1) != first and moves(200001, 7) != moves(200001, 1)
        assert moves(200002, 0) != moves(200001, 1)
        # the cycle: 8 microbatches per step from wherever the run starts
        Config.GRAD_ACCUMULATION_STEPS = 8
        holder = types.SimpleNamespace(_accumulated=0)
        ticks = [PlZonkey._accumulation_tick(holder) for _ in range(20)]
        assert [i + 1 for i, t in enumerate(ticks) if t] == [8, 16] and holder._accumulated == 4
        Config.GRAD_ACCUMULATION_STEPS = 1
        holder = types.SimpleNamespace(_accumulated=0)
        assert all(PlZonkey._accumulation_tick(holder) for _ in range(5)) and holder._accumulated == 0
        import inspect
        source = inspect.getsource(PlZonkey.training_step)
        assert "_accumulation_tick()" in source and "layer.aux_micro = self._accumulated" in source
        assert "batch_idx + 1" not in source
    finally:
        _restore(saved)
    print("rows: their own draws in every microbatch of a step; the optimizer steps on whole cycles")


def test_a_slot_outside_the_level_below_names_no_window():
    """build_edit_source: a child position outside the packed range of the level below gets no
    window (-1), not the window of the last child in range."""
    import types
    from models.edit_negatives import _Source, build_edit_source
    windows = torch.randn(2, 4, 8)
    row_at = torch.tensor([[0, 1, 2, 3, 4, 5, -1, -1]])
    lower = _Source(torch.zeros(6, 3, 4), torch.ones(6, 3), torch.ones(6, 3), torch.zeros(6, 3, dtype=torch.long), None, None, row_at, None)
    position = torch.tensor([[[0, 0], [0, 1], [0, 2], [0, 3]], [[0, 4], [0, 5], [0, 6], [0, 7]]])
    child_ids = torch.arange(10, 16)[None, :]                       # six children in the buffer: positions 6 and 7 are outside
    source = build_edit_source(types.SimpleNamespace(level=1, k=1), windows, torch.ones(2, 4), torch.ones(2, 4),
                               torch.zeros(2, dtype=torch.long), torch.full((2,), 4), None, child_ids, position,
                               torch.tensor([2]), lower_source=lower)
    assert source.child_rows.tolist() == [[0, 1, 2, 3], [4, 5, -1, -1]]
    assert source.weights.tolist() == [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
    print("edit source: a slot outside the level below's range names no window")


def test_backward_and_a_second_step_with_the_rows_on():
    from test_parent_time_token import _keep, _restore
    from models.zonkey import aggregate_leveled_losses
    saved = _keep()
    try:
        model, batch = _model_and_batch([0.5, 0.5, 0.5], True, interface=True)      # the longest path
        for step in range(2):
            torch.manual_seed(50 + step)
            _, losses = model(batch)
            total, _ = aggregate_leveled_losses(losses)
            model.zero_grad()
            total.backward()
            assert torch.isfinite(total)
            assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            for layer in model.layers:
                layer.push_clean_to_queue()          # the next step's pool holds queued codes too
        assert all(float(level["metric_aux_rows"]) >= 2 for level in losses)
    finally:
        _restore(saved)
    print("backward: finite gradients over two steps, with queued codes in the pool")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
