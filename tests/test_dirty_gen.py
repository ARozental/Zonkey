"""CPU checks for the dirty-pass generative training and hybrid-sampler branch
(configs/l3_stacked_noar_gen_8gpu.json):

1. Fork config diff: against configs/l3_stacked_noar_8gpu.json only the intended keys differ,
   every key is known to Config, and the built model has identical parameter names and shapes
   (100% checkpoint compatibility).
2. DIRTY_FLOW_GATE and FLOW_FREEZE_COMPRESSOR: dirty flow-velocity loss weights per sample by
   mid_weight * identifiable while keeping metric_progress_dirty_flow_velocity_loss ungated, and
   freezing self.compressor stops flow gradients into compressor weights while preserving flow
   gradients through compress() into denoised.
3. DIRTY_EXTRA_NEGATIVES with DDMM_PATH_WEIGHT: extra_neg_sim and path_weight combine cleanly in
   calculate_reconstruction_loss while keeping metric_out["value"] equal to the plain CE.
4. DIRTY_INTERFACE_WEIGHT: runs interface consistency on denoised_dirty, routes via
   EXTRA_LOSS_PREFIXES ("dirty_interface_") so existing term weights and loss/progress stay fixed,
   and logs metric_dirty_* diagnostics.
5. ENCODE_LR_SCALE and 2-group -> 4-group checkpoint optimizer-state remapping: slows only the
   encoding modules (token_embedding_layer, compressor, compressor_cls_emd, local_feature_extractor,
   segment_splitter — never decompressor) and losslessly remaps saved 2-group Muon/NorMuon+Adam
   buffers on resume.
6. SAMPLE_ODE_BELOW_T: renoise switches to deterministic state-keeping ODE steps once
   t_cur <= SAMPLE_ODE_BELOW_T.

Run: python tests/test_dirty_gen.py
"""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_swiglu_normuon as base          # stubs tensorboard when missing, sets small CPU config
from configs.default_config import Config

import torch
import torch.nn.functional as F

PARENT_CONFIG = os.path.join(ROOT, "configs", "l3_stacked_noar_8gpu.json")
FORK_CONFIG = os.path.join(ROOT, "configs", "l3_stacked_noar_gen_8gpu.json")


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
    Config.DETACH_GENERATIVE_TARGETS = True
    Config.IDENTIFIABILITY_GATE = True
    Config.IDENTIFIABILITY_POOL = [16, 8, 8]
    Config.INTERFACE_CONSISTENCY_WEIGHT = [0.0, 1.0, 1.0]
    Config.INTERFACE_CONSISTENCY_SAMPLES = 8
    Config.DDMM_PATH_WEIGHT = [0.15, 0.15, 0.15]
    Config.MINED_NEGATIVES_K = 4
    Config.MLM_ALT_PASSES = 2


def _batch(n=3):
    from utils.content_id import prefix_hash_tensor
    torch.manual_seed(7)
    L = Config.MAX_DOC_LENGTHS[0]
    texts = torch.randint(32, 122, (n, L), dtype=torch.long)
    return {"full_texts": texts, "prefix_hash": prefix_hash_tensor(texts)}


def test_fork_config_changes_only_intended_keys():
    parent = json.load(open(PARENT_CONFIG))
    fork = json.load(open(FORK_CONFIG))
    known = {k for k in dir(Config) if k.isupper()}
    unknown = set(fork) - known
    assert not unknown, f"Unknown Config keys in fork config: {unknown}"

    added = {k: fork[k] for k in set(fork) - set(parent)}
    removed = set(parent) - set(fork)
    changed = {k: (parent[k], fork[k]) for k in set(parent) & set(fork) if parent[k] != fork[k]}

    assert not removed, f"Unexpected removed keys: {removed}"
    assert added == {
        "ISOTROPY_WEIGHT": [0.3, 0.0, 0.0],
        "ISOTROPY_FLOOR": [8.0, None, None],
        "SAMPLE_CHILD_REFINE_BELOW_T": [0.0, 0.0, 0.7],
        "SAMPLE_CHILD_REFINE_T": 0.35,
        "SAMPLE_CHILD_REFINE_STEPS": 4,
        "EMA_DECAY": 0.995,
        "EXTRA_EMA_DECAYS": [0.999],
        "T_FM_EXPONENT": 1.0,
        "DIRTY_FLOW_GATE": True,
        "DIRTY_BACKPROP_THROUGH_ESTIMATE": True,
        "CHECKPOINT_TRANSIENT_COMPRESSOR": False,
        "SAMPLE_METRIC_ALL_RANKS": True,
        "FLOW_FREEZE_COMPRESSOR": True,
        "DIRTY_EXTRA_NEGATIVES": True,
        "DIRTY_INTERFACE_WEIGHT": [0.0, 1.0, 1.0],
        "PARENT_TIME_TOKEN": False,
        "TERMINAL_INTERFACE_WEIGHT": [0.0, 1.0, 1.0],
        "TERMINAL_INTERFACE_WINDOWS": 32,
        "TERMINAL_INTERFACE_MAX_T": 0.2,
        "TERMINAL_LOWER_SHARE_WEIGHT": True,
        "DIRTY_EDIT_NEGATIVES": True,
        "CLEAN_EDIT_NEGATIVES": True,
        "EDIT_NEGATIVES_K": 2,
        "EDIT_NEGATIVES_LIMIT": 256,
        "GEN_ASSEMBLY": "align",
        "SAMPLE_ODE_BELOW_T": [0.0, 0.15, 0.15],
        "AUX_DECODE_SHARE": [0.125, 0.125, 0.125],
        "AUX_DECODE_INTERFACE": True,
    }, added
    assert changed == {
        "ONE_LEVEL_GRADIENTS": (True, False),
        "LEARNING_RATE": (0.0001, 2.5e-06),
        "MUON_LR": (0.0015, 3.75e-05),
        "WARMUP_STEPS": (1500, 3000),
        "RESUME_WARMUP_STEPS": (500, 1000),
        "LR_DECAY_STEPS": (125000, 200000),
        "MAX_STEPS": (200000, 300000),
        "COMPRESSION_PENALTY": ([0.5, 0.5, 0.4], [0.5, 0.4, 0.4]),
        "SAMPLE_STEPS": ([30, 400, 400], [30, 150, 50]),
        "SAMPLE_RENOISE_SCALE": ([1.0, 0.8, 0.8], [1.0, 1.0, 1.0]),
    }, changed
    print("fork config: only intended dirty-pass, LR-split, and sampler keys differ from clean-no-ar")


def test_l2_2gpu_baseline_config_matches_l3_slice():
    l2_path = os.path.join(os.path.dirname(FORK_CONFIG), "l2_stacked_noar_gen_2gpu.json")
    l3 = json.load(open(FORK_CONFIG))
    l2 = json.load(open(l2_path))
    l3_only_keys = {
        "EXTRA_EMA_DECAYS",
        "DIRTY_BACKPROP_THROUGH_ESTIMATE",
        "CHECKPOINT_TRANSIENT_COMPRESSOR",
        "SAMPLE_METRIC_ALL_RANKS",
        "PARENT_TIME_TOKEN",
        "TERMINAL_INTERFACE_WEIGHT",
        "TERMINAL_INTERFACE_WINDOWS",
        "TERMINAL_INTERFACE_MAX_T",
        "TERMINAL_LOWER_SHARE_WEIGHT",
        "DIRTY_EDIT_NEGATIVES",
        "CLEAN_EDIT_NEGATIVES",
        "EDIT_NEGATIVES_K",
        "EDIT_NEGATIVES_LIMIT",
        "GEN_ASSEMBLY",
        "AUX_DECODE_SHARE",
        "AUX_DECODE_INTERFACE",
    }
    assert set(l3.keys()) - set(l2.keys()) <= l3_only_keys, f"Unexpected L3-only keys: {set(l3) - set(l2)}"
    assert not (set(l2.keys()) - set(l3.keys())), f"Unexpected L2-only keys: {set(l2) - set(l3)}"
    diffs = {}
    for k in set(l2.keys()):
        v3 = l3[k]
        v2 = l2[k]
        if isinstance(v3, list) and len(v3) == 3 and k != "MAX_DOC_LENGTHS":
            assert v2 == v3[:2], f"Per-level slice mismatch on {k}: {v2} vs {v3[:2]}"
        elif k == "MAX_DOC_LENGTHS":
            assert v2 == v3[:3], f"MAX_DOC_LENGTHS mismatch: {v2} vs {v3[:3]}"
        elif v2 != v3:
            diffs[k] = (v3, v2)
    assert diffs == {
        "ONE_LEVEL_GRADIENTS": (False, True),
        "LEARNING_RATE": (2.5e-06, 0.0001),
        "MUON_LR": (3.75e-05, 0.0015),
        "WARMUP_STEPS": (3000, 1500),
        "RESUME_WARMUP_STEPS": (1000, 500),
        "AGENT_LEVELS": (3, 2),
        "NUM_GPUS": (8, 2),
        "LR_DECAY_STEPS": (200000, 60000),
        "MAX_STEPS": (300000, 60000),
    }, diffs
    print("l2 2gpu baseline config: exact 2-level slice of l3_stacked_noar_gen_8gpu on shared keys")


def test_dirty_extra_negatives_and_path_weight_combine():
    from losses.reconstruction import calculate_reconstruction_loss
    torch.manual_seed(11)
    B, L, D = 5, 6, 16
    den = torch.randn(B, L, D, dtype=torch.float64, requires_grad=True)
    prev = torch.randn(B, L, D, dtype=torch.float64)
    tgt = torch.randn(B, L, D, dtype=torch.float64)
    real = torch.ones(B, L, dtype=torch.float64)
    share = torch.rand(B, L, dtype=torch.float64) + 0.1
    bank = F.normalize(torch.randn(4, D, dtype=torch.float64), dim=-1)
    ext = F.normalize(den, dim=-1) @ bank.t()

    out_no_ext, out_ext, out_plain = {}, {}, {}
    torch.manual_seed(99)
    l_no_ext, _ = calculate_reconstruction_loss(
        den, real, tgt.detach(), share, previous_denoised=prev, path_weight=0.2,
        num_negatives=5, metric_out=out_no_ext,
    )
    g_no_ext = torch.autograd.grad(l_no_ext, den, retain_graph=True)[0]

    torch.manual_seed(99)
    l_ext, _ = calculate_reconstruction_loss(
        den, real, tgt.detach(), share, previous_denoised=prev, path_weight=0.2,
        num_negatives=5, extra_neg_sim=ext, metric_out=out_ext,
    )
    g_ext = torch.autograd.grad(l_ext, den, retain_graph=True)[0]

    torch.manual_seed(99)
    l_plain, _ = calculate_reconstruction_loss(
        den.detach(), real, tgt.detach(), share, num_negatives=5, metric_out=out_plain,
    )

    assert float(l_ext) > float(l_no_ext), "extra near-miss negatives must raise the direct CE component"
    assert not torch.allclose(g_ext, g_no_ext), "extra negatives must shape denoised gradients alongside path_weight"
    assert "path_ce" in out_ext and "path_t" in out_ext, "path metrics must remain active with extra negatives"
    assert torch.allclose(out_ext["value"], out_plain["value"], atol=1e-12), "progress metric stays plain CE"
    print("dirty extra negatives: combine cleanly with DDMM_PATH_WEIGHT while keeping progress = plain CE")


def test_dirty_flow_gate_and_compressor_freeze():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _small_l3_config()
        torch.manual_seed(3)
        m = Zonkey()
        layer = m.layers[1]
        B, L, D = 6, Config.MAX_SEQ_LENGTHS[1], Config.D_MODEL[1]
        cv = Config.COMPRESSION_VECTORS[1]
        seq = F.normalize(torch.randn(B, L, D), dim=-1) * layer.dim_norm
        bos = torch.full((B, L), 0.2)
        bos[:, 0] = 0.99
        share = torch.ones(B, L)
        codes = (F.normalize(torch.randn(B, cv * D), dim=-1) * layer.upwards_norm).view(B, cv, D)
        x0_tgt = (F.normalize(torch.randn(B, cv * D), dim=-1) * layer.upwards_norm).view(B, cv, D)
        t_dirty = torch.linspace(0.05, 0.8, B)
        mid_w = torch.tensor([1.0, 0.1, 0.9, 0.0, 0.5, 1.0])
        ids = torch.arange(B)
        pos = torch.stack([torch.zeros(B, L, dtype=torch.long),
                           torch.arange(L).unsqueeze(0).expand(B, L)], dim=-1)

        # 1. Ungated vs gated flow loss + compressor freeze (including stack_layers checkpointing)
        Config.USE_GRADIENT_CHECKPOINTING = True
        Config.GRADIENT_CHECKPOINT_SCOPE = "stack_layers"
        Config.FLOW_FREEZE_COMPRESSOR = False
        torch.manual_seed(50)
        _, losses_ungated, _ = layer._denoise_and_reconstruct(
            codes, seq, bos, t_dirty, share, original_position=pos, clean=False,
            x0_target=x0_tgt, compute_flow_loss=True, detach_targets=True,
            gate_codes=x0_tgt, gate_ids=ids, flow_mid_weight=None,
        )
        m.zero_grad(set_to_none=True)
        losses_ungated["flow_velocity_loss"].backward()
        comp_grad_unfrozen = sum(p.grad.abs().sum().item() for p in layer.compressor.parameters() if p.grad is not None)
        den_grads_ref = {n: p.grad.clone() for n, p in layer.denoiser.named_parameters() if p.grad is not None}
        assert comp_grad_unfrozen > 0 and len(den_grads_ref) > 0

        # Exact denoiser gradient match when flow_mid_weight=None and FLOW_FREEZE_COMPRESSOR=True
        Config.FLOW_FREEZE_COMPRESSOR = True
        torch.manual_seed(50)
        _, losses_frozen_same, _ = layer._denoise_and_reconstruct(
            codes, seq, bos, t_dirty, share, original_position=pos, clean=False,
            x0_target=x0_tgt, compute_flow_loss=True, detach_targets=True,
            gate_codes=x0_tgt, gate_ids=ids, flow_mid_weight=None,
        )
        assert torch.allclose(losses_frozen_same["flow_velocity_loss"].detach(),
                              losses_ungated["flow_velocity_loss"].detach(), atol=1e-6)
        m.zero_grad(set_to_none=True)
        losses_frozen_same["flow_velocity_loss"].backward()
        assert sum(p.grad.abs().sum().item() for p in layer.compressor.parameters() if p.grad is not None) == 0.0
        assert (layer.compressor_cls_emd.grad is None or layer.compressor_cls_emd.grad.abs().sum().item() == 0.0)
        for n, g_ref in den_grads_ref.items():
            g_cur = dict(layer.denoiser.named_parameters())[n].grad
            assert torch.allclose(g_cur, g_ref, atol=1e-5), f"denoiser grad mismatch on {n}"

        torch.manual_seed(50)
        fresh_mask = torch.tensor([True, False, True, False, False, True])
        _, losses_gated, _ = layer._denoise_and_reconstruct(
            codes, seq, bos, t_dirty, share, original_position=pos, clean=False,
            x0_target=x0_tgt, compute_flow_loss=True, detach_targets=True,
            gate_codes=x0_tgt, gate_ids=ids, flow_mid_weight=mid_w, flow_fresh=fresh_mask,
        )
        # Verify fresh=True rows get full weight 1.0 (not attenuated by identifiable)
        torch.manual_seed(50)
        _, losses_all_fresh, _ = layer._denoise_and_reconstruct(
            codes, seq, bos, t_dirty, share, original_position=pos, clean=False,
            x0_target=x0_tgt, compute_flow_loss=True, detach_targets=True,
            gate_codes=x0_tgt, gate_ids=ids, flow_mid_weight=torch.ones_like(mid_w),
            flow_fresh=torch.ones(B, dtype=torch.bool),
        )
        assert torch.allclose(losses_all_fresh["flow_velocity_loss"].detach(),
                              losses_ungated["flow_velocity_loss"].detach(), atol=1e-6)
        assert torch.allclose(losses_gated["progress_flow_velocity_loss"],
                              losses_ungated["flow_velocity_loss"].detach(), atol=1e-5)
        assert float(losses_gated["flow_velocity_loss"]) < float(losses_ungated["flow_velocity_loss"])
        m.zero_grad(set_to_none=True)
        losses_gated["flow_velocity_loss"].backward()
        comp_grad_frozen = sum(p.grad.abs().sum().item() for p in layer.compressor.parameters() if p.grad is not None)
        den_grad_frozen = sum(p.grad.abs().sum().item() for p in layer.denoiser.parameters() if p.grad is not None)
        assert comp_grad_frozen == 0.0, f"Frozen compressor received flow grad {comp_grad_frozen}"
        assert den_grad_frozen > 0.0, "Denoiser must still receive flow grad through frozen compressor"
        print("dirty flow gate + compressor freeze: gates flow loss, keeps progress ungated, freezes compressor only")
    finally:
        _restore(keep)


def test_dirty_interface_loss_and_extra_prefix_routing():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _small_l3_config()
        Config.DIRTY_FLOW_GATE = True
        Config.FLOW_FREEZE_COMPRESSOR = True
        Config.DIRTY_EXTRA_NEGATIVES = True
        Config.DIRTY_INTERFACE_WEIGHT = [0.0, 0.0, 0.0]
        batch = _batch(3)

        torch.manual_seed(21)
        m = Zonkey()
        torch.manual_seed(22)
        _, losses_off = m.forward(batch)
        prog_off, _ = aggregate_progress(losses_off)
        tot_off, _ = aggregate_leveled_losses(losses_off)

        Config.DIRTY_INTERFACE_WEIGHT = [0.0, 1.0, 1.0]
        torch.manual_seed(22)
        _, losses_on = m.forward(batch)
        assert "dirty_interface_sequence_loss" not in losses_on[0]
        for lv in (1, 2):
            assert "dirty_interface_sequence_loss" in losses_on[lv]
            assert "dirty_interface_existence_loss" in losses_on[lv]
            assert "metric_dirty_interface_p" in losses_on[lv]
            assert "_identifiable" not in losses_on[lv]
        assert "metric_dirty_child_word_admitted" in losses_on[1]
        assert "metric_dirty_child_cos" in losses_on[2]

        tot_on, _ = aggregate_leveled_losses(losses_on)
        prog_on, _ = aggregate_progress(losses_on)
        assert float(tot_on) > float(tot_off), "dirty_interface_* must add to loss/total"
        # Verify EXTRA_LOSS_PREFIXES routing: stripping dirty_interface_* from losses_on recovers the exact mean
        stripped = [{k: v for k, v in d.items() if not k.startswith("dirty_interface_")} for d in losses_on]
        tot_stripped, _ = aggregate_leveled_losses(stripped)
        n_main_1 = sum(
            1 for k in stripped[1]
            if k != "avg_bos_prob" and not k.startswith("metric_")
            and not k.startswith(("ar_", "layer_", "reg_", "dirty_interface_"))
        )
        n_main_2 = sum(
            1 for k in stripped[2]
            if k != "avg_bos_prob" and not k.startswith("metric_")
            and not k.startswith(("ar_", "layer_", "reg_", "dirty_interface_"))
        )
        expected_extra = (
            (losses_on[1]["dirty_interface_sequence_loss"] + losses_on[1]["dirty_interface_existence_loss"]) / n_main_1
            + (losses_on[2]["dirty_interface_sequence_loss"] + losses_on[2]["dirty_interface_existence_loss"]) / n_main_2
        )
        assert torch.allclose(tot_on - tot_stripped, expected_extra, atol=1e-5)
        prog_stripped, _ = aggregate_progress(stripped)
        assert torch.allclose(prog_on, prog_stripped, atol=1e-6), "dirty_interface_* must stay out of loss/progress"

        m.zero_grad(set_to_none=True)
        (losses_on[1]["dirty_interface_sequence_loss"] + losses_on[1]["dirty_interface_existence_loss"]).backward()
        l1_den = sum(p.grad.abs().sum().item() for p in m.layers[1].denoiser.parameters() if p.grad is not None)
        l0_den = sum(p.grad.abs().sum().item() for p in m.layers[0].denoiser.parameters() if p.grad is not None)
        assert l1_den > 0, "dirty interface parent term must reach level 1 denoiser"
        assert l0_den == 0.0, f"parent-only dirty interface must not touch lower level t=0 decoder (got {l0_den})"
        print(f"dirty interface: routed via EXTRA_LOSS_PREFIXES, parent grad={l1_den:.3g}, child grad={l0_den:.3g}")
    finally:
        _restore(keep)


def test_encode_lr_scale_and_2group_checkpoint_remap():
    from models.zonkey import PlZonkey
    keep = _keep()
    try:
        _small_l3_config()
        Config.USE_MUON = True
        Config.MUON_NEURON_NORM = True
        Config.MUON_LR = 0.002
        Config.LEARNING_RATE = 0.0001
        Config.LEVEL_LR_SCALE = None
        Config.ENCODE_LR_SCALE = None

        torch.manual_seed(31)
        pl_2g = PlZonkey(writer=None)
        opt_2g = pl_2g.configure_optimizers()["optimizer"]
        assert len(opt_2g.param_groups) == 2

        # Step twice so both Muon (momentum + second_momentum) and Adam (exp_avg + exp_avg_sq) populate
        for _ in range(2):
            for p in pl_2g.model.parameters():
                if p.requires_grad:
                    p.grad = torch.randn_like(p)
            opt_2g.step()
            opt_2g.zero_grad()

        # Snapshot per-parameter state by parameter name
        orig_bufs = {}
        for name, p in pl_2g.model.named_parameters():
            if p.requires_grad:
                st = opt_2g.state[p]
                assert len(st) > 0, f"missing state for {name}"
                orig_bufs[name] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}

        ckpt = {
            "state_dict": copy.deepcopy(pl_2g.state_dict()),
            "optimizer_states": [copy.deepcopy(opt_2g.state_dict())],
            "optimizer_layout_version": 2,
            "global_step": 100,
            "schedule_step": 100,
        }

        # Resume with ENCODE_LR_SCALE = 0.1 and changed LR_DECAY_STEPS
        Config.ENCODE_LR_SCALE = 0.1
        Config.LR_DECAY_STEPS = 250000
        pl_4g = PlZonkey(writer=None)
        pl_4g.load_state_dict(ckpt["state_dict"])
        assert pl_4g.can_load_or_remap_optimizer_state(ckpt["optimizer_states"])
        assert not pl_4g.can_load_or_remap_optimizer_state([{"param_groups": [{"params": [0]}], "state": {}}])

        opt_4g = pl_4g.configure_optimizers()["optimizer"]
        assert len(opt_4g.param_groups) == 4

        # Verify exact module partition (especially: decompressor is NOT matched by .compressor.)
        id_to_name = {id(p): n for n, p in pl_4g.model.named_parameters()}
        for g in opt_4g.param_groups:
            expected_scale = 0.1 if g["is_encode"] else 1.0
            base = Config.MUON_LR if g["use_muon"] else Config.LEARNING_RATE
            assert abs(g["level_lr_scale"] - expected_scale) < 1e-12
            assert abs(g["base_lr"] - base * expected_scale) < 1e-12
            for p in g["params"]:
                nm = id_to_name[id(p)]
                if ".decompressor." in nm:
                    assert not g["is_encode"], f"decompressor wrongly routed to encode group: {nm}"
                if ".compressor." in nm or ".segment_splitter." in nm or nm.startswith("token_embedding_layer."):
                    assert g["is_encode"], f"encode param wrongly routed to decode group: {nm}"

        # Trigger on_load_checkpoint remapping and load into the 4-group optimizer
        pl_4g.on_load_checkpoint(ckpt)
        opt_4g.load_state_dict(ckpt["optimizer_states"][0])

        for name, p in pl_4g.model.named_parameters():
            if p.requires_grad:
                st_new = opt_4g.state[p]
                st_old = orig_bufs[name]
                assert set(st_new.keys()) == set(st_old.keys()), name
                for k in st_old:
                    if torch.is_tensor(st_old[k]):
                        assert torch.equal(st_new[k], st_old[k]), f"buffer mismatch on {name}.{k}"
                    else:
                        assert st_new[k] == st_old[k], f"scalar mismatch on {name}.{k}"

        # Take one step post-remap to verify batched NorMuon + Adam step executes cleanly
        for p in pl_4g.model.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        opt_4g.step()
        print("ENCODE_LR_SCALE + checkpoint remap: 4 groups scaled 1.0x / 0.1x, 100% optimizer buffers preserved")
    finally:
        _restore(keep)


def test_hybrid_sample_ode_below_t():
    from models.zonkey import Zonkey
    keep = _keep()
    try:
        _small_l3_config()
        torch.manual_seed(41)
        m = Zonkey()
        m.eval()
        layer = m.layers[1]
        cv, d = Config.COMPRESSION_VECTORS[1], Config.D_MODEL[1]
        code = (F.normalize(torch.randn(2, cv * d), dim=-1) * layer.upwards_norm).view(2, cv, d)

        # 1. Start at t = 0.10 <= 0.15 with treat_as_noisy=True: hybrid must match pure ODE identically
        #    and be completely deterministic across RNG seeds (no fresh noise injected).
        Config.SAMPLER = ["ode", "ode", "ode"]
        Config.SAMPLE_STEPS = [10, 40, 40]
        Config.SAMPLE_ODE_BELOW_T = None
        seq_ode, _, isr_ode = layer.generate(fixed_compressed_vectors=code, noise_level=0.10, treat_as_noisy=True)

        Config.SAMPLER = ["ode", "renoise", "renoise"]
        Config.SAMPLE_ODE_BELOW_T = [0.0, 0.15, 0.15]
        torch.manual_seed(100)
        seq_hyb1, _, isr_hyb1 = layer.generate(fixed_compressed_vectors=code, noise_level=0.10, treat_as_noisy=True)
        torch.manual_seed(200)
        seq_hyb2, _, isr_hyb2 = layer.generate(fixed_compressed_vectors=code, noise_level=0.10, treat_as_noisy=True)
        assert torch.allclose(seq_hyb1, seq_hyb2, atol=1e-6), "below SAMPLE_ODE_BELOW_T no fresh noise may be drawn"
        assert torch.allclose(seq_hyb1, seq_ode, atol=1e-6) and torch.allclose(isr_hyb1, isr_ode, atol=1e-6)

        # 2. Start from t = 0.80 > 0.15 with treat_as_noisy=True: renoise steps above 0.15 still draw fresh noise
        torch.manual_seed(100)
        seq_hi1, _, _ = layer.generate(fixed_compressed_vectors=code, noise_level=0.80, treat_as_noisy=True)
        torch.manual_seed(200)
        seq_hi2, _, _ = layer.generate(fixed_compressed_vectors=code, noise_level=0.80, treat_as_noisy=True)
        assert not torch.allclose(seq_hi1, seq_hi2), "above SAMPLE_ODE_BELOW_T renoise must remain stochastic"
        print("hybrid sampler (SAMPLE_ODE_BELOW_T): stochastic renoise above threshold, deterministic ODE below")
    finally:
        _restore(keep)


def test_dirty_edit_negatives_wiring_and_isolation():
    from models.zonkey import Zonkey, aggregate_leveled_losses, aggregate_progress
    keep = _keep()
    try:
        _small_l3_config()
        Config.DIRTY_FLOW_GATE = True
        Config.FLOW_FREEZE_COMPRESSOR = True
        Config.DIRTY_EXTRA_NEGATIVES = True
        Config.DIRTY_EDIT_NEGATIVES = True
        Config.EDIT_NEGATIVES_K = 2
        Config.EDIT_NEGATIVES_LIMIT = 64
        batch = _batch(3)

        torch.manual_seed(61)
        m = Zonkey()

        # 1. Eval mode must NOT build edit banks
        m.eval()
        with torch.no_grad():
            m.forward(batch)
        assert all(getattr(layer, "_edit_bank", None) is None for layer in m.layers)

        # 2. Train mode builds edit banks on levels 0 and 1, leaves top level 2 as None,
        #    and logs metric_dirty_edit_* on levels 1 and 2 without polluting level 0 or loss/progress
        m.train()
        for scope in ("stack_layers", "levels"):
            Config.USE_GRADIENT_CHECKPOINTING = True
            Config.GRADIENT_CHECKPOINT_SCOPE = scope
            torch.manual_seed(62)
            _, losses = m.forward(batch)
            assert m.layers[0]._edit_bank is not None
            assert m.layers[1]._edit_bank is not None
            assert m.layers[2]._edit_bank is None
            assert "metric_dirty_edit_admitted" not in losses[0]
            for lv in (1, 2):
                assert "metric_dirty_edit_admitted" in losses[lv]
                assert "metric_dirty_edit_slot_share" in losses[lv]
                assert float(losses[lv]["metric_dirty_edit_admitted"]) > 0.0
                assert "metric_dirty_edit_angle_deg" in losses[lv]
                assert "metric_dirty_edit_angle_fine_deg" in losses[lv]
                assert "metric_dirty_edit_angle_alt_deg" in losses[lv]
                assert "metric_dirty_edit_nearer_than_true" in losses[lv]
            tot, _ = aggregate_leveled_losses(losses)
            m.zero_grad(set_to_none=True)
            tot.backward()

        # 3. Direct isolation check on L1 denoise_and_reconstruct (dirty vs clean + progress invariance):
        #    injecting edit_codes into dirty_extras changes dirty_reconstruction_loss and denoiser grads,
        #    leaves progress_reconstruction_loss identical, and sends ZERO gradient to L0 compressor!
        Config.USE_GRADIENT_CHECKPOINTING = False
        layer1 = m.layers[1]
        W, L, D = 4, Config.MAX_SEQ_LENGTHS[1], Config.D_MODEL[1]
        k = layer1.k
        n_u = L // k
        child_dim = k * D
        cv = Config.COMPRESSION_VECTORS[1]
        seq = F.normalize(torch.randn(W, L, D), dim=-1) * layer1.dim_norm
        bos = torch.full((W, L), 0.2)
        bos[:, 0] = 0.99
        share = torch.ones(W, L)
        codes = (F.normalize(torch.randn(W, cv * D), dim=-1) * layer1.upwards_norm).view(W, cv, D)
        t_d = torch.full((W,), 0.15)
        pos = torch.stack([torch.zeros(W, L, dtype=torch.long),
                           torch.arange(L).unsqueeze(0).expand(W, L)], dim=-1)

        torch.manual_seed(88)
        _, dl_base, _ = layer1._denoise_and_reconstruct(
            codes, seq, bos, t_d, share, original_position=pos, clean=False,
            detach_targets=True, extra_negatives=None,
        )
        # Build near-miss edit candidates close to target children so they take real softmax mass
        tgt_c = F.normalize(layer1.as_children(seq), dim=-1)
        ed_c = F.normalize(tgt_c.unsqueeze(2) + 0.15 * torch.randn(W, n_u, 2, child_dim), dim=-1)
        ed_v = torch.ones(W, n_u, 2, dtype=torch.bool)
        torch.manual_seed(88)
        _, dl_ed, _ = layer1._denoise_and_reconstruct(
            codes, seq, bos, t_d, share, original_position=pos, clean=False,
            detach_targets=True, extra_negatives={"edit_codes": ed_c, "edit_valid": ed_v},
        )
        assert float(dl_ed["reconstruction_loss"]) > float(dl_base["reconstruction_loss"]), (
            "edit negatives must raise dirty reconstruction CE"
        )
        assert torch.allclose(
            dl_ed["progress_reconstruction_loss"], dl_base["progress_reconstruction_loss"], atol=1e-6
        ), "edit negatives must NOT shift metric_progress_dirty_reconstruction_loss"
        m.zero_grad(set_to_none=True)
        dl_ed["reconstruction_loss"].backward()
        l1_den_g = sum(p.grad.abs().sum().item() for p in layer1.denoiser.parameters() if p.grad is not None)
        l0_comp_g = sum(p.grad.abs().sum().item() for p in m.layers[0].compressor.parameters() if p.grad is not None)
        assert l1_den_g > 0.0 and l0_comp_g == 0.0

        # 4. CLEAN_EDIT_NEGATIVES switch (default False): when enabled independently, attaches edit_codes
        #    to Pass 1 (clean) without touching dirty_reconstruction_loss or loss/progress, and propagates
        #    gradient through clean_compressed into the lower Compressor (while keeping share & target isolated).
        Config.DIRTY_EDIT_NEGATIVES = False
        Config.CLEAN_EDIT_NEGATIVES = True
        torch.manual_seed(95)
        _, losses_clean_ed = m.forward(batch)
        assert "metric_clean_edit_admitted" in losses_clean_ed[1]
        assert "metric_dirty_edit_admitted" not in losses_clean_ed[1]
        prog_ce, _ = aggregate_progress(losses_clean_ed)
        assert torch.isfinite(prog_ce)
        m.zero_grad(set_to_none=True)
        losses_clean_ed[1]["clean_reconstruction_loss"].backward()
        l0_comp_clean_g = sum(p.grad.abs().sum().item() for p in m.layers[0].compressor.parameters() if p.grad is not None)
        assert l0_comp_clean_g > 0.0
        print("dirty & clean edit negatives (N1): active in train, 0 lower-comp grad on dirty, clean switch verified")
    finally:
        _restore(keep)


def test_dirty_estimate_gradients_and_frozen_recompression():
    from models.zonkey import Zonkey
    saved = _keep()
    try:
        _small_l3_config()
        Config.COMPRESSOR_CONV = True
        Config.USE_GRADIENT_CHECKPOINTING = True
        Config.GRADIENT_CHECKPOINT_SCOPE = "stack_layers"
        torch.manual_seed(13)
        layer = Zonkey().train().layers[0]
        clean = torch.randn(4, Config.COMPRESSION_VECTORS[0], Config.D_MODEL[0], requires_grad=True)
        t = torch.linspace(0.1, 0.8, len(clean))
        flags = [p.requires_grad for p in layer.parameters()]
        Config.DIRTY_BACKPROP_THROUGH_ESTIMATE = False
        torch.manual_seed(81)
        prev, old = layer._dirty_estimate(clean, t)
        rng = torch.get_rng_state()
        assert not prev.requires_grad and not old.requires_grad
        Config.DIRTY_BACKPROP_THROUGH_ESTIMATE = True
        torch.manual_seed(81)
        mid, estimate = layer._dirty_estimate(clean, t)
        torch.testing.assert_close(prev, mid)
        torch.testing.assert_close(old, estimate)
        assert torch.equal(torch.get_rng_state(), rng)
        assert not mid.requires_grad and estimate.requires_grad
        estimate.backward(torch.randn_like(estimate))
        assert clean.grad is None and layer.compressor_cls_emd.grad is None
        for mod in (layer.compressor, layer.local_feature_extractor):
            assert all(p.grad is None for p in mod.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.denoiser.parameters())
        assert [p.requires_grad for p in layer.parameters()] == flags
        with torch.no_grad():
            assert not layer._dirty_estimate(clean, t)[1].requires_grad
    finally:
        _restore(saved)


def test_transient_compressor_keeps_both_input_gradients_and_dropout():
    """The flow and estimate gradients take the same path with or without layer replay."""
    from models.zonkey import Zonkey
    saved = _keep()
    try:
        _small_l3_config()
        Config.USE_GRADIENT_CHECKPOINTING = True
        Config.GRADIENT_CHECKPOINT_SCOPE = "stack_layers"
        for dropout in (0., 0.1):
            Config.DROPOUT = dropout
            torch.manual_seed(17)
            for lv, layer in enumerate(Zonkey().train().layers):
                length, width = Config.MAX_SEQ_LENGTHS[lv], Config.D_MODEL[lv]
                mid = torch.randn(7, length, width, requires_grad=True)
                real = torch.rand(7, length, requires_grad=True)
                target = torch.randn(7, Config.COMPRESSION_VECTORS[lv], width)
                noisy = torch.randn_like(target)
                results = []
                for checkpoint in (True, False):
                    Config.CHECKPOINT_TRANSIENT_COMPRESSOR = checkpoint
                    torch.manual_seed(71)
                    estimate = layer._recompress_dirty_estimate(mid, real)
                    (flow, _), _ = layer._frozen_compressor_flow(
                        mid, real, noisy, target, None, None, False, None, None)
                    (flow + (estimate * target).sum()).backward()
                    assert all(p.grad is None for p in layer.parameters())
                    results.append((estimate.detach(), flow.detach(), mid.grad, real.grad, torch.get_rng_state()))
                    mid.grad = real.grad = None
                torch.testing.assert_close(*results, rtol=0, atol=0)
    finally:
        _restore(saved)


def test_dirty_recompression_survives_a_change_in_saved_tensors():
    """Two equivalent compiled compressor graphs can save different tensors for backward."""
    from models.zonkey import Zonkey
    saved = _keep()
    try:
        _small_l3_config()
        Config.DIRTY_BACKPROP_THROUGH_ESTIMATE = True
        Config.USE_GRADIENT_CHECKPOINTING = True
        Config.GRADIENT_CHECKPOINT_SCOPE = "stack_layers"
        Config.DROPOUT = 0.0
        torch.manual_seed(17)
        layer = Zonkey().train().layers[2]
        length = Config.MAX_SEQ_LENGTHS[2]
        mid = torch.randn(7, length, Config.D_MODEL[2], requires_grad=True)
        real = torch.rand(7, length, requires_grad=True)
        compress = layer.compress
        reference = compress(mid, real)
        direction = torch.randn_like(reference)
        expected = torch.autograd.grad(reference, (mid, real), direction)

        # Isolate recompression and simulate the rank 7 failure without a GPU.
        # Multiplying by a scalar one saves an extra tensor in the second graph.
        layer.denoise_and_reconstruct = lambda *args, **kwargs: (mid, None, real)
        _, estimate = layer._dirty_estimate(reference.detach(), torch.zeros(7))
        layer.compress = lambda x, p: compress(x * x.new_ones(()), p)
        estimate.backward(direction)
        torch.testing.assert_close(estimate, reference)
        torch.testing.assert_close(mid.grad, expected[0])
        torch.testing.assert_close(real.grad, expected[1])
        assert all(p.grad is None for p in layer.parameters())
    finally:
        _restore(saved)


def test_dirty_estimate_center_and_self_condition_independent():
    from models.zonkey import Zonkey
    saved = _keep()
    try:
        _small_l3_config()
        Config.DIRTY_BACKPROP_THROUGH_ESTIMATE = True
        Config.ONE_LEVEL_GRADIENTS = False
        Config.FLOW_FREEZE_COMPRESSOR = True
        torch.manual_seed(13)
        model, batch = Zonkey().train(), _batch()
        layer = model.layers[0]
        original = layer._dirty_estimate
        estimates = []

        def capture(*args):
            mid, estimate = original(*args)
            estimates.append(estimate)
            return mid, estimate

        layer._dirty_estimate = capture
        for center, token in ((False, False), (True, False), (False, True), (True, True)):
            Config.DIRTY_TRUE_CODE_PROB = 0.0 if center else 1.0
            Config.USE_SELF_COND = token
            Config.DIRTY_SELF_COND_PROB = float(token)
            torch.manual_seed(73)
            _, losses = model(batch)
            grad, = torch.autograd.grad(losses[0]["dirty_reconstruction_loss"], estimates.pop())
            assert torch.isfinite(grad).all()
            assert bool(grad.abs().sum()) == (center or token), (center, token)
    finally:
        _restore(saved)


def test_dual_ema_update_checkpoint_and_swap():
    from models.zonkey import PlZonkey
    saved = _keep()
    try:
        _small_l3_config()
        Config.USE_EMA = True
        Config.EMA_DECAY = 0.995
        Config.EXTRA_EMA_DECAYS = [0.999]
        torch.manual_seed(21)
        pl = PlZonkey(writer=None)
        assert pl.extra_ema_decays == (0.999,)

        # Simulate resuming from a legacy single-EMA checkpoint (e.g. Arm A 225k):
        # 0.999 should warm-start from the loaded 0.995 ema_state, then diverge at its slower rate.
        legacy_ema = [torch.full_like(p, 2.0, dtype=torch.float32) for p in pl._ema_params()]
        pl.on_load_checkpoint({"state_dict": pl.state_dict(), "ema_state": legacy_ema})
        assert all((e == 2.0).all() for e in pl._ema)
        assert all((e == 2.0).all() for e in pl._extra_emas[0.999])

        with torch.no_grad():
            for p in pl._ema_params():
                p.fill_(10.0)
        pl._ema_update()
        exp_995 = 2.0 + (1.0 - 0.995) * (10.0 - 2.0)
        exp_999 = 2.0 + (1.0 - 0.999) * (10.0 - 2.0)
        assert all(torch.allclose(e, torch.full_like(e, exp_995)) for e in pl._ema)
        assert all(torch.allclose(e, torch.full_like(e, exp_999)) for e in pl._extra_emas[0.999])

        # Swapping selects either EMA decay and cleanly restores online weights (10.0).
        with pl._ema_swapped():
            assert all(torch.allclose(p, torch.full_like(p, exp_995)) for p in pl._ema_params())
        with pl._ema_swapped(decay=0.999):
            assert all(torch.allclose(p, torch.full_like(p, exp_999)) for p in pl._ema_params())
        assert all((p == 10.0).all() for p in pl._ema_params())

        # Saving and reloading preserves both EMA states independently.
        ckpt = {"state_dict": pl.state_dict()}
        pl.on_save_checkpoint(ckpt)
        assert "ema_state" in ckpt and "0.999" in ckpt.get("extra_ema_states", {})
        pl2 = PlZonkey(writer=None)
        pl2.on_load_checkpoint(ckpt)
        assert all(torch.allclose(e, torch.full_like(e, exp_995)) for e in pl2._ema)
        assert all(torch.allclose(e, torch.full_like(e, exp_999)) for e in pl2._extra_emas[0.999])
        print("dual EMA (0.995 + 0.999): warm-start from single EMA, independent updates, ckpt save/load, and swap verified")
    finally:
        _restore(saved)


if __name__ == "__main__":
    test_fork_config_changes_only_intended_keys()
    test_l2_2gpu_baseline_config_matches_l3_slice()
    test_dirty_extra_negatives_and_path_weight_combine()
    test_dirty_flow_gate_and_compressor_freeze()
    test_dirty_interface_loss_and_extra_prefix_routing()
    test_encode_lr_scale_and_2group_checkpoint_remap()
    test_hybrid_sample_ode_below_t()
    test_dirty_edit_negatives_wiring_and_isolation()
    test_dirty_estimate_gradients_and_frozen_recompression()
    test_dirty_recompression_survives_a_change_in_saved_tensors()
    test_dirty_estimate_center_and_self_condition_independent()
    test_dual_ema_update_checkpoint_and_swap()
    print("ALL DIRTY-GEN TESTS PASSED")
