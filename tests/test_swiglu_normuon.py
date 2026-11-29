"""CPU checks for three switches that default to the old behavior: FF_ACTIVATION "swiglu" (same weight
count as the GELU block), FF_DIM_RATIO per level, and MUON_NEURON_NORM (NorMuon: the authors'
normuon_update in the reference optimizer, its batched form in the fast one), plus a stacked
three-level model with codes of 4 / 2 / 2 vectors, in which every level reads one token per child.

Run: python tests/test_swiglu_normuon.py
"""
import copy
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:                                         # the model code imports a SummaryWriter; none is needed here
    import tensorboard  # noqa: F401
except ImportError:
    class _NoWriter:
        def __init__(self, *a, **k): pass
        def __getattr__(self, name): return lambda *a, **k: None
    for _name, _attrs in (("tensorboard", {}), ("tensorboard.main", {}), ("torch.utils.tensorboard", {"SummaryWriter": _NoWriter})):
        _m = types.ModuleType(_name); _m.__dict__.update(_attrs); sys.modules[_name] = _m

from configs.default_config import Config

Config.DEVICE = "cpu"
Config.COMPILE_TRANSFORMER_STACKS = False

import torch

from muon import (FastSingleDeviceMuonWithAuxAdam, SingleDeviceMuonWithAuxAdam, normuon_update,
                  zeropower_via_newtonschulz5)


def _count(module):
    return sum(p.numel() for p in module.parameters())


def test_swiglu_block_matches_the_gelu_block_in_size():
    from models.transformer import make_feed_forward, SwiGLU, ff_ratio
    old_act, old_ratio = Config.FF_ACTIVATION, Config.FF_DIM_RATIO
    try:
        for d, ratio in ((128, 4), (512, 4), (1024, 3)):
            Config.FF_ACTIVATION = "gelu"
            gelu = make_feed_forward(d, d * ratio)
            Config.FF_ACTIVATION = "swiglu"
            swi = make_feed_forward(d, d * ratio)
            assert isinstance(swi, SwiGLU) and not isinstance(gelu, SwiGLU)
            rel = abs(_count(swi) - _count(gelu)) / _count(gelu)
            assert rel < 0.01, (d, ratio, _count(swi), _count(gelu))
            x = torch.randn(3, 5, d)
            y = swi(x)
            assert y.shape == x.shape and torch.isfinite(y).all()
            y.sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in swi.parameters())
        # width 1024 at ratio 3: the gate is exactly twice the width
        Config.FF_ACTIVATION = "swiglu"
        assert make_feed_forward(1024, 3 * 1024).w_out.in_features == 2048
        Config.FF_DIM_RATIO = [4, 4, 3]
        assert [ff_ratio(l) for l in range(3)] == [4.0, 4.0, 3.0] and ff_ratio(5) == 3.0
        Config.FF_DIM_RATIO = 4
        assert ff_ratio(0) == ff_ratio(2) == 4.0
    finally:
        Config.FF_ACTIVATION, Config.FF_DIM_RATIO = old_act, old_ratio


def _model(dev):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 128),
                               torch.nn.GELU(), torch.nn.Linear(128, 64), torch.nn.Linear(64, 128)).to(dev)


def _groups(model, **muon_extra):
    muon = [p for p in model.parameters() if p.ndim == 2]
    other = [p for p in model.parameters() if p.ndim != 2]
    return [dict(params=muon, lr=0.01, momentum=0.95, weight_decay=0.0, use_muon=True, **muon_extra),
            dict(params=other, lr=1e-3, eps=1e-7, use_muon=False)]


def _run_pair(extra, steps=5, wd=0.01):
    ref = _model("cpu")
    fast = copy.deepcopy(ref)
    g_ref, g_fast = _groups(ref, **extra), _groups(fast, **extra)
    g_ref[0]["weight_decay"] = g_fast[0]["weight_decay"] = wd
    opt_ref, opt_fast = SingleDeviceMuonWithAuxAdam(g_ref), FastSingleDeviceMuonWithAuxAdam(g_fast)
    for step in range(steps):
        torch.manual_seed(step)
        x = torch.randn(32, 64)
        for model, opt in ((ref, opt_ref), (fast, opt_fast)):
            model(x).pow(2).mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
    worst = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(ref.parameters(), fast.parameters()))
    return ref, fast, opt_ref, opt_fast, worst


def test_neuron_norm_off_is_plain_muon():
    ref, fast, opt_ref, opt_fast, worst = _run_pair(dict(neuron_norm=False))
    assert worst < 2e-2, worst                       # bf16 rounding inside Newton-Schulz, as in test_fast_optimizer
    assert all("second_momentum_buffer" not in st for st in opt_fast.state.values())
    assert all("second_momentum_buffer" not in st for st in opt_ref.state.values())


def test_fast_normuon_matches_the_authors_function():
    """The reference optimizer calls the authors' normuon_update; the fast one must take the same steps."""
    ref, fast, opt_ref, opt_fast, worst = _run_pair(dict(neuron_norm=True, neuron_beta2=0.95))
    assert worst < 2e-2, worst
    for pr, pf in zip(ref.parameters(), fast.parameters()):
        if pr.ndim == 2:
            vr, vf = opt_ref.state[pr]["second_momentum_buffer"], opt_fast.state[pf]["second_momentum_buffer"]
            assert vr.shape == vf.shape == (pr.shape[0], 1)
            assert float((vr - vf).abs().max() / vr.abs().max()) < 2e-2
    # and it is not plain Muon: the same run without the switch ends elsewhere
    plain = _run_pair(dict(neuron_norm=False))[1]
    assert max(float((a - b).abs().max()) for a, b in zip(plain.parameters(), fast.parameters())) > 1e-4


def test_neuron_norm_keeps_the_step_length_and_evens_out_the_rows():
    torch.manual_seed(1)
    k, m, n = 3, 24, 40
    G = torch.randn(k, m, n) * torch.logspace(-2, 1, m).view(1, m, 1)     # rows of very different size
    U = zeropower_via_newtonschulz5(G, steps=5).float()
    v = [torch.zeros(m, 1) for _ in range(k)]
    N = FastSingleDeviceMuonWithAuxAdam.neuron_normalize(U.clone(), v, beta2=0.95)
    # the update is as long as plain Muon's
    assert torch.allclose(N.norm(dim=(-2, -1)), U.norm(dim=(-2, -1)), rtol=1e-4)
    # from a zero state every row leaves with the same root mean square
    rms = N.square().mean(dim=-1).sqrt()
    assert float(rms.std(dim=-1).max() / rms.mean()) < 1e-3, rms
    # the running mean after one step: (1 - beta2) * mean_j U_ij^2, no bias correction
    assert torch.allclose(torch.stack(v).squeeze(-1), 0.05 * U.square().mean(dim=-1), rtol=1e-4, atol=1e-12)
    # one matrix through the authors' function gives the same update as the batched form
    g = G[0].clone()
    upd = normuon_update(g, torch.zeros(m, n), torch.zeros(m, 1), beta=0.0, beta2=0.95)      # beta 0: momentum = gradient
    U0 = zeropower_via_newtonschulz5(G[0], steps=5).float()
    N0 = FastSingleDeviceMuonWithAuxAdam.neuron_normalize(U0.unsqueeze(0), [torch.zeros(m, 1)], beta2=0.95)[0]
    assert torch.allclose(upd, N0 * max(1, m / n) ** 0.5, rtol=1e-3, atol=1e-5)


def test_neuron_norm_trains_and_keeps_its_state():
    model = _model("cpu")
    opt = FastSingleDeviceMuonWithAuxAdam(_groups(model, neuron_norm=True, neuron_beta2=0.95))
    torch.manual_seed(5)
    x, y = torch.randn(64, 64), torch.randn(64, 128)
    first = None
    for step in range(60):
        loss = (model(x) - y).pow(2).mean()
        first = float(loss) if first is None else first
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert float(loss) < 0.7 * first, (first, float(loss))
    mats = [p for p in model.parameters() if p.ndim == 2]
    assert all(opt.state[p]["second_momentum_buffer"].shape == (p.shape[0], 1) for p in mats)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # the state survives a save and a load, and a group restored without the new keys still steps
    sd = copy.deepcopy(opt.state_dict())
    opt2 = FastSingleDeviceMuonWithAuxAdam(_groups(model, neuron_norm=True))
    opt2.load_state_dict(sd)
    assert all(torch.equal(opt2.state[p]["second_momentum_buffer"], opt.state[p]["second_momentum_buffer"]) for p in mats)
    for g in sd["param_groups"]:
        g.pop("neuron_norm", None); g.pop("neuron_beta2", None)
    opt3 = FastSingleDeviceMuonWithAuxAdam(_groups(model))
    opt3.load_state_dict(sd)
    (model(x) - y).pow(2).mean().backward()
    opt3.step()


# The settings these tests start from: a three-level training configuration, before _stacked_config
# shrinks it to a model a CPU can train.
_BASE = dict(
    NUM_DECOMPRESSOR_LAYERS=[1, 1, 1], NUM_SPLITTER_LAYERS=[1, 1, 1], LEARNING_RATE=0.0001, MUON_LR=0.002,
    MUON_WEIGHT_DECAY=0.01, LR_SCHEDULE='exponential', WARMUP_STEPS=2000, RESUME_WARMUP_STEPS=500,
    LR_DECAY_STEPS=640000, MIN_LR_RATIO=0.1, USE_MUON=True, POS='sinusoidal', EPS=1e-07,
    COVERAGE_WEIGHT=[0.02, 0.02, 0.02], SAVE_EVERY_N_STEPS=5000, PRINT_EVERY_N_STEPS=5000, MAX_EPOCHS=4,
    COMPRESSION_PENALTY=[0.01, 0.01, 0.01], GRAD_CLIP_VAL=1.0, DRIFTING_NUM_RANDOM=[128, 32, 32],
    MLM_WEIGHT=[1.0, 1.0, 1.0], DIRTY_MLM_WEIGHT=[1.0, 1.0, 1.0],
    DIRTY_RECONSTRUCTION_WEIGHT=[2.0, 2.0, 2.0], CLEAN_RECONSTRUCTION_WEIGHT=[2.0, 2.0, 2.0],
    NOISE_STEP_SIZE=[0.05, 0.05, 0.05], NOISE_LAST_STEP_SIZE=[0.05, 0.05, 0.05],
    NUM_FAKE_NEGATIVES=[8, 0, 0], INTERFACE_CONSISTENCY_WEIGHT=[0.0, 1.0, 1.0],
    EXISTS_WEIGHT=[0.5, 0.5, 0.5], LEVEL_LOSS_WEIGHT=[1, 1, 1], FLOW_VELOCITY_WEIGHT=[1.0, 1.0, 1.0],
    CLEAN_NOISE_T_RANGE=[0.0001, 0.03], CLEAN_NOISE_EXACT_FRACTION=0.25, CLEAN_NEIGHBOR_FRACTION=0.5,
    CLEAN_NEIGHBOR_MAX_STEP=0.4, DETACH_GENERATIVE_TARGETS=True, IDENTIFIABILITY_GATE=True,
    SHARE_TOTAL_FLOOR=0.5, BOUNDARY_HEAD_READS_DRAFT=[True, True, True], ONE_LEVEL_GRADIENTS=False,
    PARALLEL_DRAFT=True, DIAGNOSTICS_EVERY_N_STEPS=250, EMPTY_CACHE_EVERY_N_STEPS=50,
    GRADIENT_CHECKPOINT_SCOPE='stack_layers', GRAD_ACCUMULATION_STEPS=1, PRECISION='32-true',
    STITCHER=True, STITCHER_REFINE=False, STITCHER_SEQUENCE_LOSS=False, STITCHER_NULL_LOSSES=False,
    MLM_LOSSES=True, MLM_ALT_PASSES=2, MLM_ALT_FRACTION=0.25, FM_PASS=False, DIRTY_TRUE_CODE_PROB=0.5,
    DIRTY_SELF_COND_PROB=0.5, DIRTY_FLOW_LOSS=True, FAST_OPTIMIZER=True, STACK_BF16=False,
    SAMPLER=['ode', 'renoise', 'renoise'], SAMPLE_STEPS=[30, 400, 400], SPLITTER_WINDOW_SIZE=[16, 16, 16],
    BETA=[2.5, 3.2, 3.2], NUM_WORKERS=12, DDMM_PATH_WEIGHT=[0.15, 0.15, 0.15], MISSED_BOUNDARY=0.01,
)


def _stacked_config():
    for k, v in _BASE.items():
        setattr(Config, k, list(v) if isinstance(v, list) else v)     # a fresh list per call
    Config.DEVICE = "cpu"
    Config.COMPILE_TRANSFORMER_STACKS = False
    Config.AGENT_LEVELS = 3
    Config.COMPRESSION_VECTORS = [4, 2, 2]
    Config.D_MODEL = [32, 128, 256]                  # each level is as wide as the code below it
    Config.TOKEN_EMBEDDING_SIZE = 32
    Config.NUM_HEADS = [4, 4, 4]
    Config.MAX_SEQ_LENGTHS = [12, 8, 8]
    Config.MAX_DOC_LENGTHS = [96, 40, 20, 10]
    Config.MAX_SEQUENCES_PER_BATCH = [200, 80, 40]
    Config.NUM_UPWARD_LAYERS = [2, 1, 1]
    Config.NUM_DENOISER_LAYERS = [2, 1, 1]
    Config.DRIFTING_QUEUE_SIZE = [64, 64, 64]
    Config.IDENTIFIABILITY_POOL = [32, 16, 16]
    Config.BATCH_SIZE = 6
    Config.INTERFACE_CONSISTENCY_SAMPLES = 32
    Config.MINED_NEGATIVES_K = 4
    Config.TARGET_BOS_PROB = [None, 0.25, 0.25]
    Config.MIN_SEGMENT_LENGTH = [4, 2, 2]
    Config.FF_DIM_RATIO = [4, 4, 3]
    Config.FF_ACTIVATION = "swiglu"
    Config.USE_GRADIENT_CHECKPOINTING = False


def test_stacked_three_levels_with_swiglu_runs():
    from models.transformer import SwiGLU
    from models.zonkey import Zonkey
    from splitter.segment_splitter import child_tokens
    keep = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    try:
        _stacked_config()
        assert [child_tokens(l) for l in range(3)] == [1, 1, 1]
        torch.manual_seed(0)
        model = Zonkey()
        model.train()
        assert any(isinstance(m, SwiGLU) for m in model.modules())
        # the top level's blocks use ratio 3: gate width 2/3 * 3 * 256 = 512
        top = model.layers[2].compressor.layers[0].ff
        assert isinstance(top, SwiGLU) and top.w_out.in_features == 512
        assert model.layers[1].compressor.layers[0].ff.w_out.in_features == 344      # 2/3 * 4 * 128, to a multiple of 8
        assert [lay.segment_splitter.min_sentence_length for lay in model.layers] == [4, 2, 2]
        texts = torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))
        leveled, losses = model.forward({"full_texts": texts})
        total = 0
        for ld in losses:
            for name, val in ld.items():
                t = val if torch.is_tensor(val) else getattr(val, "tensor", None)
                if t is None or name.startswith("metric_") or name == "avg_bos_prob" or not t.requires_grad:
                    continue
                total = total + (t if t.ndim == 0 else t.mean())
        total.backward()
        assert torch.isfinite(total)
        assert not [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    finally:
        for k, v in keep.items():
            setattr(Config, k, v)


def test_trainer_builds_normuon_groups_and_steps():
    """The trainer's own optimizer setup with MUON_NEURON_NORM: the Muon groups carry the switch,
    a few steps run, and every weight matrix under Muon gets its second-moment buffer."""
    from models.zonkey import PlZonkey
    keep = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    try:
        _stacked_config()
        Config.USE_MUON = True
        Config.LEVEL_LR_SCALE = None
        Config.FREEZE_LEVELS_UNTIL = None
        Config.MUON_NEURON_NORM = True
        torch.manual_seed(0)
        pl = PlZonkey()
        opt = pl.configure_optimizers()["optimizer"]
        muon_groups = [g for g in opt.param_groups if g["use_muon"]]
        assert muon_groups and all(g["neuron_norm"] and g["neuron_beta2"] == 0.95 for g in muon_groups)
        model = pl.model
        model.train()
        for step in range(3):
            torch.manual_seed(10 + step)
            texts = torch.randint(3, 60, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]))
            leveled, losses = model.forward({"full_texts": texts})
            total = 0
            for ld in losses:
                for name, val in ld.items():
                    t = val if torch.is_tensor(val) else getattr(val, "tensor", None)
                    if t is None or name.startswith("metric_") or name == "avg_bos_prob" or not t.requires_grad:
                        continue
                    total = total + (t if t.ndim == 0 else t.mean())
            assert torch.isfinite(total)
            total.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        stepped = [p for g in muon_groups for p in g["params"] if p.requires_grad]
        assert stepped and all(opt.state[p]["second_momentum_buffer"].shape == (p.shape[0], 1) for p in stepped)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        Config.MUON_NEURON_NORM = False
        plain = PlZonkey().configure_optimizers()["optimizer"]
        assert not any(g.get("neuron_norm", False) for g in plain.param_groups)
    finally:
        for k, v in keep.items():
            setattr(Config, k, v)


if __name__ == "__main__":
    test_swiglu_block_matches_the_gelu_block_in_size()
    test_neuron_norm_off_is_plain_muon()
    test_fast_normuon_matches_the_authors_function()
    test_neuron_norm_keeps_the_step_length_and_evens_out_the_rows()
    test_neuron_norm_trains_and_keeps_its_state()
    test_stacked_three_levels_with_swiglu_runs()
    test_trainer_builds_normuon_groups_and_steps()
    print("ok")
