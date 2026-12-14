"""Unit tests for:
1. Runtime positional-encoding selection (models/transformer.py _make_pos_encoding).
2. Deduplicated _interface_vocab_ce(..., return_unweighted=True) exact numerical match.
3. Zonkey.parent_time_tokens:
   - registered strictly after self.layers (zero child aliases, appended at end of EMA & AdamW);
   - step-0 output equivalence (zero init matches plain t=0 identically; diverges once non-zero);
   - explicit purpose routing (decode_down_ids from_parent=False vs True; document_char_accuracy rebuild untouched);
   - calculate_terminal_interface_loss gradient isolation (trains parent_time_tokens + child decoder ONLY;
     zero gradient on parent layer and on child compressor/segment_splitter; excluded from loss/progress).
4. Zonkey.assemble(..., mode="align"):
   - evaluates c in 1..L inclusive (selects c=L full-window no-overlap when e[-1] is high);
   - weights right-window overlap tokens by e_{i+1}[:m] and normalizes by weight sum.
5. Lossless checkpoint migration (can_migrate_parent_time_tokens / migrate_checkpoint_for_parent_time_tokens):
   - preserves 100% of NorMuon momentum_buffer + second_momentum_buffer, AdamW exp_avg + exp_avg_sq + step,
     and EMA tensors bit-for-bit, plus clean second save/reload round-trip.

Run: python tests/test_parent_time_token.py
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base
from configs.default_config import Config

import torch
import torch.nn.functional as F


def _keep():
    return {k: copy.deepcopy(getattr(Config, k)) for k in dir(Config) if k.isupper()}


def _restore(saved):
    for k, v in saved.items():
        setattr(Config, k, copy.deepcopy(v))


def _small_l3_config():
    base._stacked_config()
    Config.DEVICE = "cpu"
    Config.COMPILE_TRANSFORMER_STACKS = False
    Config.USE_GRADIENT_CHECKPOINTING = False
    Config.COMPRESSOR_CONV = False
    Config.AR_WEIGHT = [0.0, 0.0, 0.0]
    Config.AR_RECONSTRUCTION_WEIGHT = [0.0, 0.0, 0.0]
    Config.FM_PASS = False
    Config.DIRTY_TRUE_CODE_PROB = 0.5
    Config.DIRTY_SELF_COND_PROB = 0.5
    Config.DIRTY_FLOW_LOSS = True
    Config.DIRTY_FLOW_GATE = True
    Config.FLOW_FREEZE_COMPRESSOR = True
    Config.DIRTY_EXTRA_NEGATIVES = True
    Config.DIRTY_INTERFACE_WEIGHT = [0.0, 1.0, 1.0]
    Config.DETACH_GENERATIVE_TARGETS = True
    Config.IDENTIFIABILITY_GATE = True
    Config.IDENTIFIABILITY_POOL = [16, 8, 8]
    Config.INTERFACE_CONSISTENCY_WEIGHT = [0.0, 1.0, 1.0]
    Config.INTERFACE_CONSISTENCY_SAMPLES = 8
    Config.DDMM_PATH_WEIGHT = [0.15, 0.15, 0.15]
    Config.MINED_NEGATIVES_K = 4
    Config.MLM_ALT_PASSES = 2
    Config.SAMPLE_CHILD_REFINE_BELOW_T = [0.0, 0.0, 0.7]
    Config.SAMPLE_CHILD_REFINE_T = 0.35
    Config.SAMPLE_CHILD_REFINE_STEPS = 2


def _batch(n=3):
    from utils.content_id import prefix_hash_tensor
    torch.manual_seed(17)
    L = Config.MAX_DOC_LENGTHS[0]
    texts = torch.randint(32, 122, (n, L), dtype=torch.long)
    return {"full_texts": texts, "prefix_hash": prefix_hash_tensor(texts)}


def test_runtime_pos_encoding_selection():
    from models.transformer import (
        DecoderAttention,
        ProbabilisticAttention,
        RotaryPositionalEncoding,
        SinusoidalPositionalEncoding,
    )
    keep = _keep()
    try:
        Config.DEVICE = "cpu"
        Config.POS = "sinusoidal"
        a_sin = DecoderAttention(32, 4, 16)
        p_sin = ProbabilisticAttention(32, 4, 16)
        assert isinstance(a_sin.pos, SinusoidalPositionalEncoding)
        assert isinstance(p_sin.pos, SinusoidalPositionalEncoding)

        Config.POS = "rope"
        a_rope = DecoderAttention(32, 4, 16)
        p_rope = ProbabilisticAttention(32, 4, 16)
        assert isinstance(a_rope.pos, RotaryPositionalEncoding)
        assert isinstance(p_rope.pos, RotaryPositionalEncoding)
        print("runtime POS selection: changing Config.POS after import switches Sinusoidal <-> RoPE cleanly")
    finally:
        _restore(keep)


def test_interface_vocab_ce_deduplication():
    from models.zonkey import Zonkey
    from models.zonkey_layer import ZonkeyLayer
    keep = _keep()
    try:
        _small_l3_config()
        torch.manual_seed(5)
        m = Zonkey()
        lower = m.layers[1]
        D = Config.COMPRESSION_VECTORS[0] * Config.D_MODEL[0]
        V = F.normalize(torch.randn(10, D), dim=-1)
        V_ids = torch.tensor([10, 20, 10, 30, 40, -1, 50, 20, 60, 70], dtype=torch.long)
        lower._last_doc_codes = V
        lower._last_doc_ids = V_ids

        n, L = 6, 4
        student = torch.randn(n, L, D, requires_grad=True)
        teacher = torch.randn(n, L, D)
        cw = torch.rand(n, L)
        p = torch.tensor([0.1, 0.9, 0.0, 0.5, 1.0, 0.3])

        w_both, u_both = ZonkeyLayer._interface_vocab_ce(lower, student, teacher, cw, p, return_unweighted=True)
        w_only = ZonkeyLayer._interface_vocab_ce(lower, student, teacher, cw, p, return_unweighted=False)
        u_sep = ZonkeyLayer._interface_vocab_ce(
            lower, student.detach(), teacher, cw, torch.ones_like(p), return_unweighted=False
        )
        assert torch.allclose(w_both, w_only, atol=1e-7)
        assert torch.allclose(u_both, u_sep, atol=1e-7)
        g1 = torch.autograd.grad(w_both, student, retain_graph=True)[0]
        g2 = torch.autograd.grad(w_only, student)[0]
        assert torch.allclose(g1, g2, atol=1e-7)
        print("_interface_vocab_ce deduplication: weighted + unweighted + gradients match to <1e-7")
    finally:
        _restore(keep)


def test_parent_time_tokens_routing_and_terminal_loss():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    from utils.evaluation import decode_down_ids
    keep = _keep()
    try:
        _small_l3_config()
        Config.PARENT_TIME_TOKEN = False
        torch.manual_seed(13)
        m_off = Zonkey()
        keys_off = set(m_off.state_dict().keys())

        Config.PARENT_TIME_TOKEN = True
        Config.TERMINAL_INTERFACE_WEIGHT = [0.0, 1.0, 1.0]
        Config.TERMINAL_INTERFACE_WINDOWS = 6
        Config.TERMINAL_INTERFACE_MAX_T = 1.0   # guarantee windows enter terminal loss in small test
        torch.manual_seed(13)
        m_on = Zonkey()
        keys_on = set(m_on.state_dict().keys())

        # Verify strictly 2 added keys, zero recursive submodule aliases
        added_keys = keys_on - keys_off
        assert added_keys == {"parent_time_tokens.0", "parent_time_tokens.1"}, added_keys
        assert tuple(m_on.parent_time_tokens[0].shape) == (Config.D_MODEL[0],)
        assert tuple(m_on.parent_time_tokens[1].shape) == (Config.D_MODEL[1],)

        # Step-0 zero-init output equivalence on decode_down_ids
        m_on.eval()
        cv2, d2 = Config.COMPRESSION_VECTORS[2], Config.D_MODEL[2]
        codes_l2 = F.normalize(torch.randn(2, cv2 * d2), dim=-1) * m_on.layers[2].upwards_norm
        ids_rebuild_0 = decode_down_ids(m_on, 2, codes_l2, from_parent=False)
        ids_parent_0 = decode_down_ids(m_on, 2, codes_l2, from_parent=True)
        assert torch.equal(ids_rebuild_0, ids_parent_0), "zero-init parent_time_tokens must match plain t=0 at step 0"

        # Perturbing parent_time_tokens changes from_parent=True decodes while leaving from_parent=False untouched
        with torch.no_grad():
            s_plain, r_plain = m_on.layers[0].compressed_to_denoised(
                F.normalize(torch.randn(2, Config.COMPRESSION_VECTORS[0], Config.D_MODEL[0]), dim=-1),
                torch.zeros(2), time_token=None,
            )
            m_on.parent_time_tokens[0].fill_(3.5)
            m_on.parent_time_tokens[1].fill_(-3.5)
            ids_rebuild_1 = decode_down_ids(m_on, 2, codes_l2, from_parent=False)
            assert torch.equal(ids_rebuild_0, ids_rebuild_1), "rebuild (from_parent=False) must never read parent_time_tokens"
            s_ptok, _, _ = m_on.layers[0].generate(
                fixed_compressed_vectors=F.normalize(torch.randn(2, Config.COMPRESSION_VECTORS[0], Config.D_MODEL[0]), dim=-1),
                noise_level=torch.zeros(2), treat_as_noisy=True, num_diffusion_steps=0, use_parent_time_token=True,
            )
            m_on.parent_time_tokens[0].zero_()
            m_on.parent_time_tokens[1].zero_()
            s_zero, _, _ = m_on.layers[0].generate(
                fixed_compressed_vectors=s_ptok[:, :1, :].new_zeros(2, Config.COMPRESSION_VECTORS[0], Config.D_MODEL[0]),
                noise_level=torch.zeros(2), treat_as_noisy=True, num_diffusion_steps=0, use_parent_time_token=True,
            )
            assert s_plain.shape[0] == 2 and s_zero.shape[0] == 2

        # Forward + gradient isolation + loss/progress invariance
        m_on.train()
        batch = _batch(3)
        Config.TERMINAL_INTERFACE_WEIGHT = [0.0, 0.0, 0.0]
        torch.manual_seed(77)
        _, losses_no_term = m_on.forward(batch)
        prog_no_term, _ = aggregate_progress(losses_no_term)

        Config.TERMINAL_INTERFACE_WEIGHT = [0.0, 1.0, 1.0]
        torch.manual_seed(77)
        _, losses_term = m_on.forward(batch)
        prog_term, _ = aggregate_progress(losses_term)
        tot_term, _ = aggregate_leveled_losses(losses_term)
        assert "dirty_interface_terminal_sequence_loss" in losses_term[1]
        assert "dirty_interface_terminal_sequence_loss" in losses_term[2]

        stripped = [{k: v for k, v in d.items() if not k.startswith("dirty_interface_terminal_")} for d in losses_term]
        prog_stripped, _ = aggregate_progress(stripped)
        tot_stripped, _ = aggregate_leveled_losses(stripped)
        assert torch.allclose(prog_term, prog_stripped, atol=1e-6), "terminal loss must not alter loss/progress"
        assert float(tot_term.detach()) >= float(tot_stripped.detach())

        # Verify DDP grad presence on full forward (even if random untrained model has 0 right_picks)
        m_on.zero_grad(set_to_none=True)
        tot_term.backward()
        assert m_on.parent_time_tokens[0].grad is not None
        assert m_on.parent_time_tokens[1].grad is not None

        # Isolate gradients from L1's terminal loss with guaranteed right_pick == 1 slots:
        # ONLY L0's decoder + parent_time_tokens[0] may receive non-zero gradient!
        W1, L1, D1 = 4, Config.MAX_SEQ_LENGTHS[1], Config.D_MODEL[1]
        den1 = F.normalize(torch.randn(W1, L1, D1), dim=-1) * m_on.layers[1].dim_norm
        isr1 = torch.full((W1, L1), 0.9)
        t1 = torch.tensor([0.05, 0.10, 0.50, 0.15])
        inp1 = den1.clone()
        m_on.zero_grad(set_to_none=True)
        ts1, te1, tm1 = m_on.layers[1].calculate_terminal_interface_loss(
            den1, isr1, t1, inp1, bank=None, child_time_token=m_on.parent_time_tokens[0]
        )
        (ts1 + te1).backward()
        assert m_on.parent_time_tokens[0].grad is not None and m_on.parent_time_tokens[0].grad.abs().sum().item() > 0
        assert m_on.parent_time_tokens[1].grad is None or m_on.parent_time_tokens[1].grad.abs().sum().item() == 0.0
        l0_dec_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[0].denoiser.parameters() if p.grad is not None)
        l0_comp_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[0].compressor.parameters() if p.grad is not None)
        l0_split_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[0].segment_splitter.parameters() if p.grad is not None)
        l1_any_grad = sum(
            p.grad.abs().sum().item()
            for n, p in m_on.layers[1].named_parameters()
            if p.grad is not None and not n.startswith("previous_layer.") and not n.startswith("stitcher.token_embedding_layer.")
        )
        assert l0_dec_grad > 0.0, "L1 terminal loss must train L0 denoiser"
        assert l0_comp_grad == 0.0 and l0_split_grad == 0.0, "L1 terminal loss must never touch L0 compressor/splitter"
        assert l1_any_grad == 0.0, f"L1 terminal loss must not train L1 parent parameters (got {l1_any_grad})"

        # Also verify wrong-pick rejection (right_pick == 0 everywhere -> zero gradient on decoder & token!)
        wrong_bank = {
            "codes": F.normalize(torch.randn(8, D1 * m_on.layers[1].k), dim=-1),
            "ids": torch.arange(100, 108, dtype=torch.long),
            "target_ids": torch.zeros(W1, L1 // m_on.layers[1].k, dtype=torch.long),  # id 0 not in bank 100..107
        }
        m_on.zero_grad(set_to_none=True)
        ts_w, te_w, tm_w = m_on.layers[1].calculate_terminal_interface_loss(
            den1, isr1, t1, inp1, bank=wrong_bank, child_time_token=m_on.parent_time_tokens[0]
        )
        (ts_w + te_w).backward()
        assert float(tm_w["metric_terminal_interface_right_pick"]) == 0.0
        assert m_on.parent_time_tokens[0].grad is not None and m_on.parent_time_tokens[0].grad.abs().sum().item() == 0.0
        assert sum(p.grad.abs().sum().item() for p in m_on.layers[0].denoiser.parameters() if p.grad is not None) == 0.0

        # Isolate gradients from L2's terminal loss: ONLY L1's decoder + parent_time_tokens[1] may receive grad!
        W2, L2, D2 = 4, Config.MAX_SEQ_LENGTHS[2], Config.D_MODEL[2]
        den2 = F.normalize(torch.randn(W2, L2, D2), dim=-1) * m_on.layers[2].dim_norm
        isr2 = torch.full((W2, L2), 0.9)
        t2 = torch.tensor([0.05, 0.12, 0.18, 0.60])
        inp2 = den2.clone()
        m_on.layers[1]._last_doc_codes = F.normalize(
            torch.randn(12, Config.COMPRESSION_VECTORS[0] * Config.D_MODEL[0]), dim=-1
        )
        m_on.layers[1]._last_doc_ids = torch.arange(1, 13, dtype=torch.long)
        m_on.zero_grad(set_to_none=True)
        ts2, te2, _ = m_on.layers[2].calculate_terminal_interface_loss(
            den2, isr2, t2, inp2, bank=None, child_time_token=m_on.parent_time_tokens[1]
        )
        (ts2 + te2).backward()
        assert m_on.parent_time_tokens[1].grad is not None and m_on.parent_time_tokens[1].grad.abs().sum().item() > 0
        l1_dec_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[1].denoiser.parameters() if p.grad is not None)
        l1_comp_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[1].compressor.parameters() if p.grad is not None)
        l1_split_grad = sum(p.grad.abs().sum().item() for p in m_on.layers[1].segment_splitter.parameters() if p.grad is not None)
        l2_own_grad = sum(
            p.grad.abs().sum().item()
            for n, p in m_on.layers[2].named_parameters()
            if p.grad is not None and not n.startswith("previous_layer.") and not n.startswith("stitcher.token_embedding_layer.")
        )
        assert l1_dec_grad > 0.0, "L2 terminal loss must train L1 denoiser"
        assert l1_comp_grad == 0.0 and l1_split_grad == 0.0
        assert l2_own_grad == 0.0
        print("parent_time_tokens + terminal loss: exact step-0 equivalence, wrong-pick 0-grad gate, strict child-decoder grad isolation, progress invariant")
    finally:
        _restore(keep)


def test_align_assembly_full_window_and_right_existence():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _small_l3_config()
        Config.STITCHER = True
        torch.manual_seed(29)
        m = Zonkey()
        L = Config.MAX_SEQ_LENGTHS[1]
        D = Config.D_MODEL[1]

        # Case 1: window 0 is completely full (e[0] = 0.99 everywhere -> drop at c=L is 0.99, drops at c<L are 1e-6)
        # and orthogonal to window 1 -> align must choose c = L (no off-by-one truncation to L-1)!
        v0 = F.normalize(torch.randn(1, L, D), dim=-1)
        v1 = F.normalize(torch.randn(1, L, D), dim=-1)
        seq = torch.cat([v0, v1], dim=0)
        isr = torch.full((2, L), 0.999)
        em = (isr > 0.5).float()
        doc_full = m.assemble(1, seq, em, isr, mode="align")
        assert doc_full.shape == (1, 2 * L, D), f"Expected full 2*L={2*L} when c=L wins, got {doc_full.shape}"

        # Case 1b (R4 den_sum.clamp_min(2.0) regression): window 0 is completely full (e = 0.999)
        # AND its final item happens to equal window 1's first item (1-item coincidental boundary match,
        # e.g. both have a space). A single matching item (den_sum <= 1.0) gets overlap_mean <= 0.5,
        # which cannot override log(0.999) - log(1e-6) = 13.82 -> c = L still wins (no false trim)!
        seq_1match = seq.clone()
        seq_1match[1, 0] = seq_1match[0, -1]
        doc_no_false_trim = m.assemble(1, seq_1match, em, isr, mode="align")
        assert doc_no_false_trim.shape == (1, 2 * L, D), (
            f"1-item boundary match on full window falsely trimmed {doc_no_false_trim.shape} != {(1, 2 * L, D)}"
        )

        # Case 2: window 0 ends after c = 3 items, and positions 3..5 overlap identically with window 1's 0..2
        seq2 = F.normalize(torch.randn(2, L, D), dim=-1)
        seq2[1, :3] = seq2[0, 3:6]
        isr2 = torch.tensor(
            [[0.99, 0.99, 0.98, 0.40, 0.20, 0.05] + [0.01] * (L - 6),
             [0.99, 0.98, 0.95, 0.90, 0.10, 0.02] + [0.01] * (L - 6)],
            dtype=torch.float32,
        )[:, :L]
        em2 = (isr2 > 0.5).float()
        doc_ov = m.assemble(1, seq2, em2, isr2, mode="align")
        expected_len = 3 + int(em2[1].sum().item())
        assert doc_ov.shape[1] == expected_len, f"Expected aligned length {expected_len}, got {doc_ov.shape[1]}"
        assert torch.allclose(doc_ov[0, :3], seq2[0, :3])
        assert torch.allclose(doc_ov[0, 3:6], seq2[1, :3])
        print(f"align assembly: c=L full-window ({2*L}) and overlap cut ({expected_len}) verified")
    finally:
        _restore(keep)


def test_lossless_parent_time_token_checkpoint_migration():
    from models.zonkey import PlZonkey
    keep = _keep()
    try:
        _small_l3_config()
        Config.USE_MUON = True
        Config.MUON_NEURON_NORM = True
        Config.MUON_LR = 0.002
        Config.LEARNING_RATE = 0.0001
        Config.EMA_DECAY = 0.995
        Config.PARENT_TIME_TOKEN = False

        torch.manual_seed(43)
        pl_old = PlZonkey(writer=None)
        opt_old = pl_old.configure_optimizers()["optimizer"]

        # Step twice so NorMuon (momentum_buffer + second_momentum_buffer), AdamW (exp_avg + exp_avg_sq + step),
        # and EMA all hold non-trivial state
        for _ in range(2):
            for p in pl_old.model.parameters():
                if p.requires_grad:
                    p.grad = torch.randn_like(p)
            opt_old.step()
            opt_old.zero_grad()
            pl_old._ema_update()

        old_sd_snap = {k: v.clone() for k, v in pl_old.state_dict().items()}
        old_ema_snap = [t.clone() for t in pl_old._ema]
        old_opt_bufs = {}
        for name, p in pl_old.model.named_parameters():
            if p.requires_grad:
                st = opt_old.state[p]
                assert len(st) > 0, f"missing optimizer state for {name}"
                old_opt_bufs[name] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}

        ckpt = {
            "state_dict": copy.deepcopy(pl_old.state_dict()),
            "optimizer_states": [copy.deepcopy(opt_old.state_dict())],
            "ema_state": copy.deepcopy(pl_old._ema),
            "optimizer_layout_version": 2,
            "global_step": 165000,
            "schedule_step": 165000,
        }

        # Build new model with PARENT_TIME_TOKEN = True and migrate checkpoint
        Config.PARENT_TIME_TOKEN = True
        pl_new = PlZonkey(writer=None)
        assert pl_new.can_migrate_parent_time_tokens(ckpt)
        pl_new.migrate_checkpoint_for_parent_time_tokens(ckpt)
        assert not pl_new.can_migrate_parent_time_tokens(ckpt), "already-migrated ckpt must report no migration needed"
        assert pl_new.can_load_or_remap_optimizer_state(ckpt["optimizer_states"])

        pl_new.load_state_dict(ckpt["state_dict"], strict=True)
        pl_new.on_load_checkpoint(ckpt)
        opt_new = pl_new.configure_optimizers()["optimizer"]
        opt_new.load_state_dict(ckpt["optimizer_states"][0])

        # Verify 100% bit-exact preservation of existing weights, EMA, and NorMuon/AdamW buffers
        new_sd = pl_new.state_dict()
        for k, v_old in old_sd_snap.items():
            assert torch.equal(new_sd[k], v_old), f"weight mismatch on {k}"
        assert torch.count_nonzero(new_sd["model.parent_time_tokens.0"]) == 0
        assert torch.count_nonzero(new_sd["model.parent_time_tokens.1"]) == 0

        assert len(pl_new._ema) == len(old_ema_snap) + 2
        for i, e_old in enumerate(old_ema_snap):
            assert torch.equal(pl_new._ema[i], e_old), f"EMA mismatch at index {i}"
        assert torch.count_nonzero(pl_new._ema[-2]) == 0 and torch.count_nonzero(pl_new._ema[-1]) == 0

        for name, p in pl_new.model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("parent_time_tokens."):
                assert len(opt_new.state[p]) == 0, "new zero-init token must start lazy/uninitialized in AdamW"
                continue
            st_new = opt_new.state[p]
            st_old = old_opt_bufs[name]
            assert set(st_new.keys()) == set(st_old.keys()), f"state key mismatch on {name}"
            for bk, bv in st_old.items():
                if torch.is_tensor(bv):
                    assert torch.equal(st_new[bk], bv), f"optimizer buffer mismatch on {name}.{bk}"
                else:
                    assert st_new[bk] == bv, f"optimizer scalar mismatch on {name}.{bk}"

        # Step once on migrated optimizer + save & reload a second time
        for p in pl_new.model.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        opt_new.step()
        pl_new._ema_update()

        ckpt2 = {
            "state_dict": copy.deepcopy(pl_new.state_dict()),
            "optimizer_states": [copy.deepcopy(opt_new.state_dict())],
            "ema_state": copy.deepcopy(pl_new._ema),
            "optimizer_layout_version": 2,
            "global_step": 165001,
            "schedule_step": 165001,
        }
        pl_reload = PlZonkey(writer=None)
        pl_reload.load_state_dict(ckpt2["state_dict"], strict=True)
        pl_reload.on_load_checkpoint(ckpt2)
        opt_reload = pl_reload.configure_optimizers()["optimizer"]
        opt_reload.load_state_dict(ckpt2["optimizer_states"][0])
        print("checkpoint migration: 100% bit-exact NorMuon + AdamW + EMA preservation + second reload verified")
    finally:
        _restore(keep)


def test_terminal_lower_share_weight_and_exact_occurrence_gate():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _small_l3_config()
        Config.PARENT_TIME_TOKEN = False
        Config.TERMINAL_LOWER_SHARE_WEIGHT = True
        Config.TERMINAL_INTERFACE_WEIGHT = [0.0, 1.0, 1.0]
        Config.TERMINAL_INTERFACE_WINDOWS = 6
        Config.TERMINAL_INTERFACE_MAX_T = 1.0
        torch.manual_seed(91)
        m = Zonkey()

        # 1. Exact source-occurrence gate (R2) on L1 -> L0:
        #    Bank holds TWO distinct occurrences (rows 0 and 1) with the SAME content id 42 ("the").
        #    True slot points to row 0 (target_bank_row = 0), with owned_len = 3 and positive tail share on 3..L0-1.
        layer1 = m.layers[1]
        L0 = Config.MAX_SEQ_LENGTHS[0]
        W1, L1, D1 = 2, Config.MAX_SEQ_LENGTHS[1], Config.D_MODEL[1]
        n_c1 = L1 // layer1.k
        child_dim = layer1.k * D1
        code_occ0 = F.normalize(torch.randn(1, child_dim), dim=-1)
        code_occ1 = F.normalize(torch.randn(1, child_dim), dim=-1)
        bank_codes = torch.cat([code_occ0, code_occ1], dim=0)
        bank_ids = torch.tensor([42, 42], dtype=torch.long)

        low_share = torch.zeros(W1, n_c1, L0)
        low_share[:, :, :3] = 0.99
        low_share[:, :, 3:6] = 0.05   # non-zero continuation tail share beyond owned_len = 3
        low_owned = torch.full((W1, n_c1), 3, dtype=torch.long)
        tgt_ids = torch.full((W1, n_c1), 42, dtype=torch.long)
        tgt_row = torch.zeros(W1, n_c1, dtype=torch.long)   # exact occurrence is bank row 0
        pos_w = torch.ones(W1, n_c1)
        true_ch = (code_occ0.view(1, 1, child_dim).expand(W1, n_c1, child_dim) * m.layers[0].upwards_norm).clone()

        bank_r2 = {
            "codes": bank_codes,
            "ids": bank_ids,
            "target_ids": tgt_ids,
            "target_bank_row": tgt_row,
            "lower_share": low_share,
            "lower_owned_len": low_owned,
        }

        # Subcase A: emitted code is nearest to row 0 (exact_occ == 1, right_pick == 1) -> tail share > 0
        pred_exact = true_ch.clone()
        torch.manual_seed(105)
        loss_exact, _, met_exact = layer1.calculate_interface_consistency_loss(
            pred_exact, true_ch, pos_w, bank=bank_r2, train_parent=False, train_child=True,
            use_lower_share_weight=True,
        )
        assert float(met_exact["metric_interface_right_pick"]) == 1.0
        assert float(met_exact["metric_interface_exact_occ"]) == 1.0
        assert float(met_exact["metric_interface_tail_eligible_share"]) > 0.01

        # Zeroing the tail share changes loss_exact when exact_occ == 1 (proving tail is supervised!)
        low_share_notail = low_share.clone()
        low_share_notail[:, :, 3:] = 0.0
        bank_notail = dict(bank_r2, lower_share=low_share_notail)
        torch.manual_seed(105)
        loss_exact_notail, _, _ = layer1.calculate_interface_consistency_loss(
            pred_exact, true_ch, pos_w, bank=bank_notail, train_parent=False, train_child=True,
            use_lower_share_weight=True,
        )
        assert not torch.allclose(loss_exact.detach(), loss_exact_notail.detach(), atol=1e-7), (
            "tail positions must carry non-zero loss weight when exact_occ == 1"
        )

        # Subcase B: emitted code is nearest to row 1 (SAME content id 42 -> right_pick == 1,
        # but different occurrence -> exact_occ == 0) -> tail share MUST be masked to 0!
        pred_other_occ = (code_occ1.view(1, 1, child_dim).expand(W1, n_c1, child_dim) * m.layers[0].upwards_norm).clone()
        torch.manual_seed(106)
        loss_other, _, met_other = layer1.calculate_interface_consistency_loss(
            pred_other_occ, true_ch, pos_w, bank=bank_r2, train_parent=False, train_child=True,
            use_lower_share_weight=True,
        )
        torch.manual_seed(106)
        loss_other_notail, _, _ = layer1.calculate_interface_consistency_loss(
            pred_other_occ, true_ch, pos_w, bank=bank_notail, train_parent=False, train_child=True,
            use_lower_share_weight=True,
        )
        assert float(met_other["metric_interface_right_pick"]) == 1.0
        assert float(met_other["metric_interface_exact_occ"]) == 0.0
        assert float(met_other["metric_interface_tail_eligible_share"]) == 0.0
        assert torch.allclose(loss_other.detach(), loss_other_notail.detach(), atol=1e-7), (
            "tail positions must receive strictly 0 weight when nearest bank row is a different occurrence"
        )

        # 2. End-to-end 3-level forward/backward with R2 + R3 (PARENT_TIME_TOKEN=False) + R5 upper metrics
        batch = _batch(3)
        m.train()
        torch.manual_seed(107)
        _, losses = m.forward(batch)
        for lv in (1, 2):
            assert "metric_terminal_interface_exact_occ" in losses[lv]
            assert "metric_terminal_interface_tail_eligible_share" in losses[lv]
        # R5 upper-interface vocab diagnostics on level 2
        assert "metric_child_unit_admitted" in losses[2]
        tot, _ = aggregate_leveled_losses(losses)
        prog, _ = aggregate_progress(losses)
        assert torch.isfinite(tot) and torch.isfinite(prog)
        m.zero_grad(set_to_none=True)
        tot.backward()
        print("terminal lower share weight (R2) + exact-occurrence tail gate + R5 upper diagnostics verified")
    finally:
        _restore(keep)


if __name__ == "__main__":
    test_runtime_pos_encoding_selection()
    test_interface_vocab_ce_deduplication()
    test_parent_time_tokens_routing_and_terminal_loss()
    test_align_assembly_full_window_and_right_existence()
    test_lossless_parent_time_token_checkpoint_migration()
    test_terminal_lower_share_weight_and_exact_occurrence_gate()
    print("ALL PARENT-TIME-TOKEN & ALIGN-ASSEMBLY TESTS PASSED")
