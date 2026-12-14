"""CPU tests for training-only, source-specific replacement negatives."""
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.default_config import Config
from models.edit_negatives import _byte_groups, make_edit_negatives


class _TraceLayer:
    """Keep every item in the code so edits are exactly observable."""
    def __init__(self, previous=None, k=1):
        self.previous_layer = previous
        self.level = previous.level + 1 if previous else 0
        self.k = k

    def as_children(self, x):
        return x.reshape(x.size(0), x.size(1) // self.k, -1)

    def norm_tokens(self, x):
        return F.normalize(self.as_children(x), dim=-1).reshape_as(x)

    def compress(self, x, existence):
        assert not torch.is_grad_enabled()
        self.last = (x.clone(), existence.clone())
        return x


def _positions(docs, starts, length):
    return torch.stack((docs[:, None].expand(-1, length),
                        starts[:, None] + torch.arange(length)), -1)


def _leaves(layer, ids, limit=20, count=2):
    ids = torch.tensor(ids)
    n, length = ids.shape
    windows = F.one_hot(ids - 64, 16).float().requires_grad_()
    # Two documents and a trailing document dropped by the batch cap.
    counts = torch.tensor([n - 1, 1, 0])
    docs = torch.repeat_interleave(torch.arange(3), counts)
    starts = torch.arange(n) * 2
    starts[-1] = 0
    pos = _positions(docs, starts, length)
    existence = torch.tensor([[1., .96, .013, .005]]).expand(n, -1)
    share = torch.tensor([[1., .95, .95, .01]]).expand(n, -1)  # misleading 3rd position
    bank = make_edit_negatives(layer, windows, existence, share, starts, starts + 2,
                               ids, None, pos, counts, limit=limit, count=count)
    return bank, windows, existence


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 4, 3])
def test_exactly_one_owned_edit_and_fixed_existence():
    torch.manual_seed(51)
    layer = _TraceLayer()
    ids = [[65, 66, 67, 68], [67, 68, 69, 70], [69, 70, 71, 72]]
    bank, windows, existence = _leaves(layer, ids)
    assert not bank.codes.requires_grad and not bank.source.windows.requires_grad
    # Eligible shares 1.0 and .95 give exactly equal sampling weights. The
    # third position's equally high share doesn't override the owned end.
    assert bank.source.weights[0].tolist() == [1., 1., 0., 0.]
    assert bank.valid.shape == (3, 4, 2)
    assert bank.valid.any(-1).tolist() == [[True, True, False, False],
                                         [True, False, False, False], [False] * 4]
    assert not bank.codes[~bank.valid].any()
    doc, index, alt = bank.valid.nonzero(as_tuple=True)
    row = bank.source.row_at[doc, index]
    mutated = bank.codes[doc, index, alt].reshape(-1, 4, 16).argmax(-1)
    diff = mutated != windows[row].argmax(-1)
    assert (diff.sum(-1) == 1).all() and not diff[:, 2:].any()
    for d, i in [(0, 0), (0, 1), (1, 0)]:
        # An independent candidate for each owned byte, no repeated positions.
        assert diff[(doc == d) & (index == i)].sum(0).tolist() == [1, 1, 0, 0]
    assert torch.equal(layer.last[1], existence[:1].expand(len(ids) * 2, -1))
    assert torch.equal(windows.argmax(-1) + 64, torch.tensor(ids))


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 4, 3])
def test_reject_noop_and_duplicate_edits():
    torch.manual_seed(32)
    layer = _TraceLayer()
    empty, *_ = _leaves(layer, [[65, 65, 66, 67], [65, 65, 66, 67]])
    assert not empty.valid.any() and not empty.codes.any()
    bank, *_ = _leaves(layer, [[65, 65, 66, 67], [66, 66, 65, 65]], count=8)
    # Each unit has only two distinct one-item edits.
    assert (bank.valid.sum(-1) <= 2).all()
    assert bank.valid.any()
    assert _leaves(layer, [[65] * 4, [66] * 4], count=0)[0] is None


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 1, 3])
def test_per_document_cap_preserves_next_document_offsets():
    torch.manual_seed(10)
    layer = _TraceLayer()
    bank, *_ = _leaves(layer, [[65, 66, 67, 68], [67, 68, 69, 70],
                              [69, 70, 71, 72], [73, 74, 75, 76]])
    assert bank.source.row_at.tolist() == [[0], [3], [-1]]
    assert not bank.source.weights[1:3].any()
    assert bank.valid[:, 0].tolist() == [[True, True], [True, True], [False, False]]
    # Reconstruct the untouched suffix, including the second document.
    first = bank.codes[:2, 0, 0].reshape(2, 4, 16).argmax(-1) + 64
    assert first[:, 2:].tolist() == [[67, 68], [75, 76]]


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 4, 3])
@patch.object(Config, "TEXT_ENCODING", "latin1")
def test_exclude_special_tokens_and_weak_or_unowned_items():
    layer = _TraceLayer()
    starts = torch.zeros(2, dtype=torch.long)
    ids = torch.tensor([[65, 0, 1, 70], [66, 1, 2, 71]])
    x = F.one_hot(ids, 72).float()
    bank = make_edit_negatives(
        layer, x, torch.ones(2, 4), torch.tensor([[.1, 1., 1., 1.]]).expand(2, -1),
        starts, starts + 3, ids, None, _positions(torch.arange(2), starts, 4),
        torch.tensor([1, 1]), limit=8, count=2,
    )
    assert not bank.source.weights.any()
    assert not bank.valid.any() and not bank.codes.any()


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 4, 3])
def test_recursive_edit_uses_the_correct_occurrence_even_without_a_cached_edit():
    torch.manual_seed(31)
    leaf = _TraceLayer()
    bank, windows, _ = _leaves(leaf, [[65, 66, 67, 68], [67, 68, 71, 72],
                                     [65, 66, 72, 71]], limit=1)
    assert bank.valid.any(-1).sum() == 1
    # Each parent owns its first child. The same prefix has different tails
    # across documents. Each complete child occupies two tokens here.
    layer = _TraceLayer(leaf, k=2)
    inputs = windows[torch.tensor([[0, 1], [2, 1]])].reshape(2, 4, -1)
    starts = torch.zeros(2, dtype=torch.long)
    parent = make_edit_negatives(
        layer, inputs, torch.ones(2, 4), torch.ones(2, 4), starts, starts + 2,
        None, torch.tensor([[8, 9, 10, 11], [8, 9, -1, -1]]),
        _positions(torch.arange(2), starts, 4), torch.tensor([1, 1]),
        limit=8, count=1, lower=bank,
    )
    assert parent.valid[:, 0, 0].all()
    edited = parent.codes[:, 0, 0].reshape(2, 2, 4, 16).argmax(-1)
    truth = inputs.reshape(2, 2, 4, 16).argmax(-1)
    assert torch.equal(edited[:, 1], truth[:, 1])
    assert torch.equal(edited[:, 0, 2:], truth[:, 0, 2:])
    assert ((edited[:, 0] != truth[:, 0]).sum(-1) == 1).all()


@patch.object(Config, "MAX_DOC_LENGTHS", [16, 4, 3, 3, 3, 3])
def test_one_byte_and_one_whole_child_at_arbitrary_depth():
    torch.manual_seed(73)
    layer = _TraceLayer()
    bank, inputs, _ = _leaves(layer, [[65, 66, 67, 68], [69, 70, 71, 72]])
    truth = inputs.argmax(-1)
    starts = torch.zeros(2, dtype=torch.long)
    for _ in range(3):
        layer = _TraceLayer(layer)
        inputs = inputs.reshape(2, 1, -1)
        bank = make_edit_negatives(
            layer, inputs, torch.ones(2, 1), torch.ones(2, 1), starts, starts + 1,
            None, torch.tensor([[10], [11]]), _positions(torch.arange(2), starts, 1),
            torch.tensor([1, 1]), limit=8, count=2, lower=bank,
        )
        assert bank.valid[:, 0].all()
        fine, whole = bank.codes[:, 0].reshape(2, 2, 4, 16).argmax(-1).unbind(1)
        assert torch.equal(fine[:, 2:], truth[:, 2:])
        assert ((fine != truth).sum(-1) == 1).all()
        assert torch.equal(whole, truth.flip(0))


@patch.object(Config, "TEXT_ENCODING", "utf8")
def test_byte_substitution_preserves_utf8():
    groups = _byte_groups(torch.arange(256))
    assert groups[:2].max() < 0
    assert groups[2] == groups[65] >= 0  # in UTF-8, id 2 is a raw byte
    for char in "Aéࠀ你퟿𐀀𐐀😀" + chr(0x10ffff):
        raw = char.encode("utf-8")
        for i, value in enumerate(raw):
            if groups[value] < 0:
                continue
            for alt in (groups == groups[value]).nonzero().flatten().tolist():
                (raw[:i] + bytes([alt]) + raw[i + 1:]).decode("utf-8")


def test_real_splitters_and_compressors_with_document_padding():
    """The production Splitter output, through two real levels of compression."""
    from test_parent_time_token import _batch, _keep, _restore, _small_l3_config
    from models.zonkey import Zonkey

    saved = _keep()
    try:
        _small_l3_config()
        torch.manual_seed(17)
        model = Zonkey()
        ids = _batch()["full_texts"]
        ids[1, -20:] = 0
        x, is_real = model.token_embedding_layer(ids), ids != 0
        child_ids = bank = None
        for layer in model.layers[:2]:
            windows, bos, _, share, _, counts, tokens, positions, _, _, starts, ends = (
                layer.segment_splitter(x, is_real, deterministic=True,
                                       input_tokens=ids if layer.level == 0 else None))
            exist = layer.bos_probs_to_inferred_real_position(bos)
            bank = make_edit_negatives(layer, windows, exist, share, starts, ends, tokens,
                                       child_ids, positions, counts, limit=8, count=2, lower=bank)
            assert bank.valid.any() and not bank.codes.requires_grad
            assert torch.isfinite(bank.codes).all()
            assert torch.allclose(bank.codes.norm(dim=-1), bank.valid.float(), atol=1e-5)
            # Pack real codes as the next layer's input, with one ID per source.
            codes = layer.compress(layer.norm_tokens(windows), exist)
            x, mask, _, child_ids = layer._pack_for_next_level(
                codes, counts, starts, ends, torch.arange(len(windows)))
            is_real = mask.bool()
            assert not bank.valid[:len(x)][~is_real].any()
            assert bank.valid.sum() <= 16
            assert bank.codes.shape[-1] == x.shape[-1]
            assert not torch.allclose(bank.codes[bank.valid],
                                      F.normalize(x, dim=-1)[:, :, None, :].expand_as(bank.codes)[bank.valid])
    finally:
        _restore(saved)


def test_edit_ce_keeps_old_weight_gradients_and_full_prediction_gradients():
    from losses.reconstruction import calculate_reconstruction_loss

    torch.manual_seed(120)
    pred = torch.randn(4, 5, 8, dtype=torch.double, requires_grad=True)
    target = torch.randn_like(pred, requires_grad=True)
    share = torch.rand(4, 5, dtype=pred.dtype, requires_grad=True)
    noise = torch.linspace(0, .8, 4, dtype=pred.dtype)
    previous = torch.randn_like(pred)
    bank = F.normalize(torch.randn(5, 8, dtype=pred.dtype), dim=-1)

    def run(k, *, edits=False, masked=False):
        extra = F.normalize(pred, dim=-1) @ bank.T
        if masked:
            extra = torch.cat([extra[..., :3], torch.full_like(extra[..., 3:], -1.)], -1)
        elif not edits:
            extra = extra[..., :3]
        progress = {}
        torch.manual_seed(42)
        value, _ = calculate_reconstruction_loss(
            pred, torch.ones_like(share), target, share, num_negatives=4,
            previous_denoised=previous, path_weight=.15, sample_weight=1 - noise,
            noise_level=noise, regression_power=1.5, metric_out=progress,
            extra_neg_sim=extra, num_edit_negatives=k,
        )
        return (value.detach(), progress["value"], *torch.autograd.grad(value, (pred, target, share)))

    original, full, routed = run(0), run(0, edits=True), run(2, edits=True)
    assert routed[0] > original[0]
    for i in (0, 2):  # full value and prediction gradient
        torch.testing.assert_close(routed[i], full[i])
    for i in (1, 3, 4):  # original progress, target and share gradients
        torch.testing.assert_close(routed[i], original[i])
    torch.testing.assert_close(run(2, masked=True), original, atol=1e-12, rtol=1e-12)


def _check_edit_routing(pass_name):
    """Pair on/off passes under identical noise, including learned Splitter shares."""
    from test_parent_time_token import _batch, _keep, _restore, _small_l3_config
    from models.zonkey import Zonkey, aggregate_progress
    loss_name = f"{pass_name}_reconstruction_loss"
    other_loss = "clean_reconstruction_loss" if pass_name == "dirty" else "dirty_reconstruction_loss"

    def isolated_draw(*args, **kwargs):
        # Hold all other training draws fixed for this paired comparison.
        with torch.random.fork_rng(devices=[]):
            return make_edit_negatives(*args, **kwargs)

    def compare_inputs(enabled, both=False):
        Config.DIRTY_EDIT_NEGATIVES = both or (enabled and pass_name == "dirty")
        Config.CLEAN_EDIT_NEGATIVES = both or (enabled and pass_name == "clean")
        torch.manual_seed(173)
        with patch("models.zonkey_layer.make_edit_negatives", side_effect=isolated_draw) as draw:
            _, losses = model(batch)
        # Enabling both passes still generates just one bank per source level.
        assert draw.call_count == (2 if enabled else 0)
        gradients = []
        for i in (1, 2):
            layer = model.layers[i]
            modules = (model.layers[i - 1].compressor, layer.segment_splitter, layer.denoiser)
            params = [p for module in modules for p in module.parameters() if p.requires_grad]
            grads = torch.autograd.grad(losses[i][loss_name], params,
                                        retain_graph=i == 1, allow_unused=True)
            by_id = {id(p): g if g is not None else torch.zeros_like(p) for p, g in zip(params, grads)}
            gradients.append([torch.cat([by_id[id(p)].flatten() for p in m.parameters() if p.requires_grad])
                              for m in modules])
        return losses, gradients

    saved = _keep()
    try:
        _small_l3_config()
        Config.PARENT_TIME_TOKEN = False
        Config.TERMINAL_INTERFACE_WEIGHT = [0., 1., 1.]
        Config.TERMINAL_LOWER_SHARE_WEIGHT = True
        Config.EDIT_NEGATIVES_LIMIT = 8
        Config.EDIT_NEGATIVES_K = 2
        torch.manual_seed(13)
        model = Zonkey().train()
        batch = _batch(3)
        before, g0 = compare_inputs(False)
        after, g1 = compare_inputs(True)
        together, gb = compare_inputs(True, both=True)
        assert torch.equal(aggregate_progress(before)[0], aggregate_progress(after)[0])
        assert torch.equal(aggregate_progress(before)[0], aggregate_progress(together)[0])
        assert torch.equal(before[0][loss_name], after[0][loss_name])
        for i in (1, 2):
            assert after[i][f"metric_{pass_name}_edit_admitted"] > 0
            assert after[i][loss_name] > before[i][loss_name]
            assert torch.equal(together[i][loss_name], after[i][loss_name])
            assert together[i][other_loss] > before[i][other_loss]
            torch.testing.assert_close(gb[i - 1], g1[i - 1], atol=0, rtol=0)
            for key in (other_loss, f"metric_progress_{loss_name}",
                        "dirty_flow_velocity_loss", "dirty_interface_terminal_sequence_loss"):
                assert torch.equal(before[i][key], after[i][key]), (i, key)
            lower, splitter, denoiser = g0[i - 1]
            new_lower, new_splitter, new_denoiser = g1[i - 1]
            assert (new_denoiser - denoiser).norm() > 0
            if pass_name == "dirty":
                # The old loss still trains both via its learned existence shares.
                assert lower.norm() > 0 and splitter.norm() > 0
                torch.testing.assert_close(new_lower, lower, atol=1e-9, rtol=1e-5)
                torch.testing.assert_close(new_splitter, splitter, atol=1e-9, rtol=1e-5)
            else:
                # Clean predictions have a live path through their input codes.
                assert (new_lower - lower).norm() > 0
    finally:
        _restore(saved)


def test_dirty_edit_routing_with_learned_splitter_shares():
    _check_edit_routing("dirty")


def test_clean_edit_input_path_stays_trainable():
    _check_edit_routing("clean")


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
    print("All edit-negative tests passed")
