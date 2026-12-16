"""CPU checks for the from-scratch run without the AR pass (configs/l3_stacked_noar_8gpu.json):

The config itself: against the run it replaces only the intended keys differ, no AR pass is built
or run anywhere, and the level above still trains the Compressor and the Splitter of the level
below (ONE_LEVEL_GRADIENTS: the codes passed upward are not detached).

Config.COMPRESSOR_CONV False: no convolution in front of the Compressor's stack; with it a code
changes with the first position behind its unit even at existence 0, without it it does not.

Config.GENERATION_EXISTENCE_CUTOFF: the cut of generated windows, for every caller that passes none.

level_k/metric_code_unit_dependence_deg, the counterpart of metric_code_tail_dependence_deg.

Config.SAMPLE_METRIC_DOCS and SAMPLE_METRIC_SAMPLES: the document accuracy and the word rate the
trainer logs at its sample prints (utils.evaluation: edit_distance, document_char_accuracy,
sample_ids, word_stats).

Run: python tests/test_clean_noar.py
"""
import json
import os
import random
import sys
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base          # stubs tensorboard when it is missing, sets the CPU config
from configs.default_config import Config

import torch
import torch.nn.functional as F

NEW_CONFIG = os.path.join(ROOT, "configs", "l3_stacked_noar_8gpu.json")
OLD_CONFIG = os.path.join(ROOT, "configs", "l3_stacked_ar_8gpu.json")


def _t(v):
    v = v if torch.is_tensor(v) else v.tensor
    return v if v.ndim == 0 else v.mean()


def _keep():
    return {k: getattr(Config, k) for k in dir(Config) if k.isupper()}


def _restore(keep):
    for k, v in keep.items():
        setattr(Config, k, v)


def _texts(seed=1):
    """Letters and spaces, so that decoded text has words."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(97, 123, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]), generator=g)
    space = torch.rand(ids.shape, generator=g) < 0.18
    return torch.where(space, torch.full_like(ids, 32), ids)


def _config(conv=False):
    """The small three-level model with the switches of the run's config."""
    base._stacked_config()
    Config.RATE_TERM = "price"
    Config.COMPRESSION_PENALTY = [0.5, 0.5, 0.4]
    Config.RATE_PRICE_POWER = [1, 3, 3]
    Config.RATE_PRICE_REFERENCE = 2.0
    Config.MISSED_BOUNDARY = 0.0
    Config.MAX_BOS_PROB = 0.99
    Config.ONE_LEVEL_GRADIENTS = True
    Config.PROBABILISTIC_ATTENTION = "bias"
    Config.AR_WEIGHT = [0.0, 0.0, 0.0]
    Config.AR_RECONSTRUCTION_WEIGHT = [0.0, 0.0, 0.0]
    Config.COMPRESSOR_CONV = bool(conv)
    Config.COMPRESSOR_CONV_LEFT_ONLY = False
    Config.SAMPLE_STEPS = [3, 3, 3]


def test_the_config_changes_only_what_it_should():
    new, old = json.load(open(NEW_CONFIG)), json.load(open(OLD_CONFIG))
    assert not [k for k in new if not hasattr(Config, k)], "every key must be a Config setting"
    changed = {k for k in set(new) | set(old) if new.get(k, "absent") != old.get(k, "absent")}
    assert changed == {
        "AR_WEIGHT", "AR_RECONSTRUCTION_WEIGHT", "AR_RANDOM_NEGATIVES", "AR_GUESS_NEGATIVES", "AR_GUESS_WEIGHT",
        "COMPRESSION_PENALTY", "RATE_PRICE_POWER", "RATE_PRICE_REFERENCE",
        "COMPRESSOR_CONV", "GENERATION_EXISTENCE_CUTOFF", "SAMPLE_METRIC_DOCS", "SAMPLE_METRIC_SAMPLES"}, changed
    assert not any(float(w) != 0.0 for w in new["AR_WEIGHT"] + new["AR_RECONSTRUCTION_WEIGHT"])
    assert not [k for k in new if k.startswith("AR_") and k not in ("AR_WEIGHT", "AR_RECONSTRUCTION_WEIGHT")]
    assert new["RATE_TERM"] == "price" and new["COMPRESSION_PENALTY"] == [0.5, 0.5, 0.4]
    assert new["RATE_PRICE_POWER"] == [1, 3, 3] and new["RATE_PRICE_REFERENCE"] == 2.0
    assert new["COMPRESSOR_CONV"] is False and new["GENERATION_EXISTENCE_CUTOFF"] == 0.5
    # what stays: the level above trains the level below, the cap, the old attention rule, no isotropy
    assert new["ONE_LEVEL_GRADIENTS"] is True and new["MAX_BOS_PROB"] == 0.99 and new["STITCHER"] is True
    for absent in ("PROBABILISTIC_ATTENTION", "ISOTROPY_WEIGHT", "COMPRESSOR_CONV_LEFT_ONLY"):
        assert absent not in new, absent
    assert Config.PROBABILISTIC_ATTENTION == "bias" and Config.ISOTROPY_WEIGHT is None      # the defaults they fall to
    assert Config.COMPRESSOR_CONV is True and Config.GENERATION_EXISTENCE_CUTOFF == 0.1     # old configs are unchanged
    assert Config.SAMPLE_METRIC_DOCS == 0 and Config.SAMPLE_METRIC_SAMPLES == 0


def test_no_ar_pass_is_built_or_run():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        for layer in model.layers:
            assert layer.ar_weight == 0.0 and layer.ar_time_token is None and layer.ar_extra_time_tokens is None
            layer.calculate_ar_losses = None          # calling it would raise
        assert not [n for n, _ in model.named_parameters() if "ar_" in n.split(".")[-1]]
        _, losses = model.forward({"full_texts": _texts()})
        assert not [k for ld in losses for k in ld if k.startswith("ar_") or k.startswith("metric_ar_")]
        assert all("average_bos_loss" in ld for ld in losses)
    finally:
        _restore(keep)


def test_the_level_above_trains_the_level_below():
    """ONE_LEVEL_GRADIENTS with the run's switches: level N's losses reach the Compressor and the
    Splitter of level N - 1 (the codes passed upward are not detached), and nothing below that."""
    from models.zonkey import Zonkey, aggregate_leveled_losses
    keep = _keep()
    try:
        _config()
        torch.manual_seed(7)
        model = Zonkey()
        model.train()
        texts = _texts(3)

        def grads_of(level):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(8)
            random.seed(8)
            _, losses = model.forward({"full_texts": texts})
            aggregate_leveled_losses(losses)[1][level].backward()
            for layer in model.layers:
                layer._pending_clean_for_queue = None
                layer._pending_ids_for_queue = None

            def size(module):
                return sum(float(p.grad.norm()) for p in module.parameters() if p.grad is not None)
            return [(size(layer.compressor), size(layer.segment_splitter)) for layer in model.layers]

        from_1 = grads_of(1)
        assert from_1[0][0] > 0 and from_1[0][1] > 0, ("level 1's losses must train level 0's Compressor and Splitter", from_1)
        from_2 = grads_of(2)
        assert from_2[1][0] > 0 and from_2[1][1] > 0, ("level 2's losses must train level 1's Compressor and Splitter", from_2)
        assert from_2[0] == (0.0, 0.0), ("one level only: level 2's losses stop above level 0", from_2)
        return from_1, from_2
    finally:
        _restore(keep)


def test_without_the_convolution():
    from models.zonkey import Zonkey
    from models.zonkey_layer import ResidualConv1d
    keep = _keep()
    try:
        moved, sizes = {}, {}
        for conv in (True, False):
            _config(conv=conv)
            torch.manual_seed(0)
            model = Zonkey()
            model.train()
            sizes[conv] = [sum(p.numel() for p in layer.compressor.parameters())
                           + sum(p.numel() for p in (layer.local_feature_extractor.parameters() if conv else []))
                           for layer in model.layers]
            names = [n for n, _ in model.named_parameters() if "local_feature_extractor" in n]
            assert bool(names) is conv, names
            moved[conv] = []
            for layer in model.layers:
                assert isinstance(layer.local_feature_extractor, ResidualConv1d) if conv else layer.local_feature_extractor is None
                L, d, own = layer.max_seq_len, layer.d_model, 5
                g = torch.Generator().manual_seed(11 + layer.level)
                x = layer.norm_tokens(torch.randn(6, L, d, generator=g))
                other = layer.norm_tokens(torch.randn(6, L, d, generator=g))
                existence = torch.zeros(6, L)
                existence[:, :own] = 1.0                                   # nothing behind the unit exists
                behind = (existence == 0).unsqueeze(-1)
                with torch.no_grad():
                    code = layer.compress(x, existence)
                    swapped = layer.compress(torch.where(behind, other, x), existence)
                assert code.shape == (6, Config.COMPRESSION_VECTORS[layer.level], d) and torch.isfinite(code).all()
                assert torch.allclose(code.reshape(6, -1).norm(dim=-1), torch.full((6,), float(layer.upwards_norm)), rtol=1e-4)
                a, b = F.normalize(code.reshape(6, -1), dim=-1), F.normalize(swapped.reshape(6, -1), dim=-1)
                moved[conv].append(float(torch.rad2deg(torch.acos((a * b).sum(-1).clamp(-1, 1))).mean()))
            if not conv:        # the whole model still trains
                _, losses = model.forward({"full_texts": _texts()})
                total = sum(_t(v) for ld in losses for k, v in ld.items()
                            if not k.startswith("metric_") and k != "avg_bos_prob" and _t(v).requires_grad)
                total.backward()
                assert torch.isfinite(total)
                assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        for l in range(3):
            d = Config.D_MODEL[l]
            assert sizes[True][l] - sizes[False][l] == 3 * d * d + d + 2 * d, (l, sizes)    # the kernel, its bias, the LayerNorm
            # at existence 0 the attention reads nothing behind the unit; the centred kernel does
            assert moved[False][l] < 0.05, (l, moved)
            assert moved[True][l] > 1.0, (l, moved)
        return moved
    finally:
        _restore(keep)


def test_generation_cut():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        counts = {}
        for layer in model.layers:
            z = torch.randn(24, Config.COMPRESSION_VECTORS[layer.level] * layer.d_model)
            kw = dict(fixed_compressed_vectors=z, noise_level=torch.zeros(24), num_diffusion_steps=0)
            Config.GENERATION_EXISTENCE_CUTOFF = 0.1
            _, mask_low, existence = layer.generate(**kw)
            Config.GENERATION_EXISTENCE_CUTOFF = 0.5
            _, mask_high, existence_again = layer.generate(**kw)
            assert torch.equal(existence, existence_again)
            assert torch.equal(mask_low, (existence > 0.1).float()) and torch.equal(mask_high, (existence > 0.5).float())
            _, mask_given, _ = layer.generate(existance_cutoff=0.3, **kw)      # a caller's own cut wins
            assert torch.equal(mask_given, (existence > 0.3).float())
            counts[layer.level] = (int(mask_low.sum()), int(mask_high.sum()))
            assert counts[layer.level][1] <= counts[layer.level][0]
        return counts
    finally:
        _restore(keep)


def test_unit_dependence_beside_tail_dependence():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        for layer in model.layers:
            layer.diagnostics_this_step = True
        _, losses = model.forward({"full_texts": _texts()})
        seen = []
        for ld in losses:
            tail, unit = float(_t(ld["metric_code_tail_dependence_deg"])), float(_t(ld["metric_code_unit_dependence_deg"]))
            assert 0.0 <= tail <= 180.0 and 0.0 <= unit <= 180.0
            seen.append((tail, unit))
        # Which swap each one makes: with a Compressor that reads the unit only, the code moves with
        # the unit and not with the text behind it; with one that reads only behind it, the reverse.
        layer = model.layers[0]
        cv, L, d, n = Config.COMPRESSION_VECTORS[0], layer.max_seq_len, layer.d_model, 16

        def reads(inside):
            def compress(x, existence):
                w = ((existence > 0.5) if inside else (existence <= 0.5)).float().unsqueeze(-1)
                v = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
                return (F.normalize(v, dim=-1) * layer.upwards_norm / cv ** 0.5).unsqueeze(1).expand(-1, cv, -1).contiguous()
            return compress

        g = torch.Generator().manual_seed(5)
        windows = layer.norm_tokens(torch.randn(n, L, d, generator=g))
        existence = torch.full((n, L), 0.01)
        existence[:, :6] = 1.0
        codes = layer.norm_tokens(torch.randn(n, cv, d, generator=g))
        out = {}
        try:
            for inside in (True, False):
                layer.compress = reads(inside)
                with torch.no_grad():
                    m = layer._code_diagnostics(codes, windows, existence, None)
                out[inside] = (float(m["metric_code_tail_dependence_deg"]), float(m["metric_code_unit_dependence_deg"]))
        finally:
            del layer.compress
        assert out[True][0] < 0.5 and out[True][1] > 20.0, out
        assert out[False][0] > 20.0 and out[False][1] < 0.5, out
        return seen
    finally:
        _restore(keep)


def test_edit_distance():
    from utils.evaluation import edit_distance

    def plain(a, b):
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            new = [i]
            for j, y in enumerate(b, 1):
                new.append(min(row[j - 1] + (x != y), row[j] + 1, new[j - 1] + 1))
            row = new
        return row[-1]

    assert edit_distance([ord(c) for c in "kitten"], [ord(c) for c in "sitting"]) == 3
    assert edit_distance([], []) == 0 and edit_distance([4, 5], []) == 2 and edit_distance([], [4, 5, 6]) == 3
    assert edit_distance(torch.tensor([7, 8, 9]), torch.tensor([7, 8, 9])) == 0
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randrange(4) for _ in range(rng.randrange(0, 30))]
        b = [rng.randrange(4) for _ in range(rng.randrange(0, 30))]
        assert edit_distance(a, b) == plain(a, b), (a, b)


def test_document_accuracy_and_samples():
    import utils.evaluation as ev
    from models.zonkey import Zonkey
    keep = _keep()
    real_decode = ev.decode_down_ids
    try:
        _config()
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        # the score: PAD and END are left out, one wrong character in four costs a quarter
        try:
            ev.decode_down_ids = lambda m, level, codes: torch.tensor([5, 6, 9, 8, 1, 0])
            assert ev.document_char_accuracy(model, 0, None, torch.tensor([5, 6, 7, 8, 1, 0, 0])) == 0.75
            assert ev.document_char_accuracy(model, 0, None, [5, 6, 9, 8]) == 1.0
            assert ev.document_char_accuracy(model, 0, None, [0, 0, 1]) is None
            ev.decode_down_ids = lambda m, level, codes: torch.tensor([3] * 40)
            assert ev.document_char_accuracy(model, 0, None, [5, 6]) == 0.0           # never below zero
        finally:
            ev.decode_down_ids = real_decode
        with torch.no_grad():
            texts = _texts(2)
            leveled, _ = model.forward({"full_texts": texts})
            for layer in model.layers:
                layer._pending_clean_for_queue = None
                layer._pending_ids_for_queue = None
            for level, layer in enumerate(model.layers):
                codes, spans = leveled[level], layer._last_packed_spans
                units = int((codes[0].abs().sum(-1) > 0).sum())
                assert units > 0 and bool((codes[0, :units].abs().sum(-1) > 0).all()), "a document's real codes are a prefix"
                first, last = int(spans[0, 0, 0]), int(spans[0, units - 1, 1])
                assert first == 0 and 0 < last <= Config.MAX_DOC_LENGTHS[0]
                assert bool((spans[0, 1:units, 0] == spans[0, :units - 1, 1]).all()), "the units' texts follow each other"
                score = ev.document_char_accuracy(model, level, codes[0, :units], texts[0, first:last])
                assert 0.0 <= score <= 1.0
            # sample_ids is the sampling evaluate() did inline
            for level in range(3):
                torch.manual_seed(40 + level)
                got = ev.sample_ids(model, level, 5)
                torch.manual_seed(40 + level)
                seq, em, isr = model.layers[level].generate(batch_size=5, noise_level=1.0)
                for i in range(5):
                    if level == 0:
                        want = ev.codes_to_ids(model, seq[i, : int(em[i].sum())])
                    else:
                        kids = model.assemble(level, seq[i : i + 1], em[i : i + 1], isr[i : i + 1]).squeeze(0)
                        want = ev.decode_down_ids(model, level - 1, kids)
                    assert got[i].dim() == 1 and torch.equal(got[i], want), (level, i)
    finally:
        _restore(keep)


class _Writer:
    def __init__(self):
        self.scalars, self.texts = {}, []

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = float(value)

    def add_text(self, tag, text, step):
        self.texts.append(text)


def test_the_sample_print_logs_both_measurements():
    import utils.evaluation as ev
    from models.zonkey import PlZonkey
    keep = _keep()
    real_vocab = ev.load_vocab
    try:
        _config()
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.PRINT_EVERY_N_STEPS = 5
        Config.GENERATION_EXISTENCE_CUTOFF = 0.5
        batch = {"full_texts": _texts(4)}

        def printed(docs, samples, vocab="given"):
            Config.SAMPLE_METRIC_DOCS, Config.SAMPLE_METRIC_SAMPLES = docs, samples
            torch.manual_seed(0)
            writer = _Writer()
            pl = PlZonkey(writer=writer)
            pl.model.train()
            if vocab == "given":
                pl._eval_vocab = {"the", "cat", "of"}
            rng = torch.get_rng_state()
            pl._print_samples(batch, 5)
            assert torch.equal(torch.get_rng_state(), rng)
            assert all(layer._pending_clean_for_queue is None for layer in pl.model.layers)
            text = writer.texts[-1]
            assert "measurement failed" not in text, text[-3000:]
            return writer.scalars, text

        # off (the default): the print is the old one and logs no numbers
        scalars, text = printed(0, 0)
        assert not scalars and "rebuilt from their level" not in text and "samples of level" not in text
        assert all(f"random seq from level {l}: " in text for l in range(3))

        # The paired assembly scorer generates codes once, then decodes each
        # assembly. Supply fixed text only inside that scorer, leaving the
        # actual generation, reconstruction and metric calculations in place.
        generation_metrics = PlZonkey._generation_metrics

        def fixed_text(pl, level, n, out):
            samples = ["the cat zzzz", "of qq"] + ["of"] * (n - 2)
            with patch.object(pl.model, "token_ids_to_text", side_effect=samples):
                generation_metrics(pl, level, n, out)

        with patch.object(PlZonkey, "_generation_metrics", fixed_text):
            scalars, text = printed(3, 4)
        for l in range(3):
            assert 0.0 <= scalars[f"samples/recon_L{l}_char_acc"] <= 1.0
            assert f"3 documents rebuilt from their level {l} codes" in text
            # words of 2 letters or more: the cat zzzz of qq of of -> 5 of 7 real; of 4 or more: zzzz -> 0 of 1
            assert abs(scalars[f"samples/gen_L{l}_word_rate"] - 5 / 7) < 1e-6
            assert scalars[f"samples/gen_L{l}_word_rate_long"] == 0.0
            assert scalars[f"samples/gen_L{l}_words_per_draw"] == 7 / 4
            assert abs(scalars[f"samples/gen_L{l}_chars"] - (12 + 5 + 2 + 2) / 4) < 1e-6
            assert f"random seq from level {l}: \nthe cat zzzz\n  4 samples of level {l}" in text
        assert len(scalars) == 15, sorted(scalars)

        # the real sampler, and no word list (it cannot be built): the lengths are logged, the rates left out
        def no_vocab(*a, **k):
            raise RuntimeError("no dataset here")
        ev.load_vocab = no_vocab
        scalars, text = printed(0, 3, vocab=None)
        assert sorted(scalars) == [f"samples/gen_L{l}_chars" for l in range(3)], sorted(scalars)
        assert "no word list for the word rates" in text

        Config.SAMPLE_METRIC_ALL_RANKS = True
        Config.SAMPLE_CHILD_REFINE_BELOW_T = [0., 0., 0.7]
        Config.SAMPLE_CHILD_REFINE_T = 0.35
        Config.SAMPLE_CHILD_REFINE_STEPS = 2
        Config.SAMPLE_STEPS = [3, 3, 3]
        scalars, _ = printed(0, 3)
        assert scalars["samples/gen_L2_draws"] == 3
        assert "samples/gen_L2_plain_chars" in scalars
        pl = PlZonkey(writer=None)
        layer = pl.model.layers[2]
        generate = layer.generate
        streams = {}

        def capture(**kwargs):
            state = torch.get_rng_state()
            result = generate(**kwargs)
            streams[kwargs["refine_children"]] = (state, torch.get_rng_state())
            return result

        with torch.no_grad(), torch.random.fork_rng(devices=[]), patch.object(layer, "generate", capture):
            first = pl._distributed_generation(3)
            assert first is not None and pl.model.training
            assert all(torch.equal(a, b) for a, b in zip(streams[False], streams[True]))
            torch.rand(5)
            assert first == pl._distributed_generation(3)
        return scalars
    finally:
        ev.load_vocab = real_vocab
        _restore(keep)


if __name__ == "__main__":
    test_the_config_changes_only_what_it_should()
    test_no_ar_pass_is_built_or_run()
    from_1, from_2 = test_the_level_above_trains_the_level_below()
    moved = test_without_the_convolution()
    counts = test_generation_cut()
    seen = test_unit_dependence_beside_tail_dependence()
    test_edit_distance()
    test_document_accuracy_and_samples()
    test_the_sample_print_logs_both_measurements()
    print("ok (gradient norms on level 0's Compressor / Splitter from level 1's losses: %.3g / %.3g, on level 1's from "
          "level 2's: %.3g / %.3g; a code moves with the text behind a unit that ends at existence 0, levels 0-2: "
          "%s degrees with the convolution, %s without; positions kept at cut 0.1 / 0.5: %s; "
          "untrained tail / unit dependence: %s)"
          % (from_1[0][0], from_1[0][1], from_2[1][0], from_2[1][1],
             [round(x, 2) for x in moved[True]], [round(x, 4) for x in moved[False]], counts,
             [(round(a, 1), round(b, 1)) for a, b in seen]))
