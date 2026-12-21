"""Scheduled encoder freezing, with the same optimizer and module layout across stages."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import test_dirty_gen as base
from configs.default_config import Config
from models.zonkey import PlZonkey, aggregate_leveled_losses

ARM_C = Path(base.FORK_CONFIG).with_name("l3_stacked_noar_gen_8gpu_arm_c.json")


@pytest.fixture(autouse=True)
def tiny_arm_c(monkeypatch):
    saved = base._keep()
    monkeypatch.setenv("LOCAL_RANK", "0")
    try:
        for name, value in json.loads(ARM_C.read_text()).items():
            assert hasattr(Config, name), name
            setattr(Config, name, value)
        base._small_l3_config()
        # Restore the run's schedule and switches after downsizing the model.
        for key, value in json.loads(ARM_C.read_text()).items():
            if key in ("LEARNING_RATE", "MUON_LR", "WARMUP_STEPS", "RESUME_WARMUP_STEPS",
                       "LR_DECAY_STEPS", "ONE_LEVEL_GRADIENTS", "DIRTY_BACKPROP_THROUGH_ESTIMATE",
                       "USE_GRADIENT_CHECKPOINTING", "MISSED_BOUNDARY", "SAMPLE_CHILD_REFINE_BELOW_T"):
                setattr(Config, key, value)
        Config.NUM_WORKERS = 0
        Config.NUM_GPUS = 1
        Config.PRINT_EVERY_N_STEPS = Config.SAMPLE_METRIC_SAMPLES = 0
        Config.DIAGNOSTICS_EVERY_N_STEPS = Config.EMPTY_CACHE_EVERY_N_STEPS = 0
        Config.LR_SCHEDULE_OFFSET = 0
        Config.USE_EMA = True
        Config.FREEZE_LEVELS_UNTIL = None
        Config.EDIT_NEGATIVES_LIMIT = 8
        Config.TERMINAL_INTERFACE_WINDOWS = 4
        torch.manual_seed(456)
        yield
    finally:
        base._restore(saved)


def test_arm_c_config_and_rates():
    a, c = (json.loads(p.read_text()) for p in (Path(base.FORK_CONFIG), ARM_C))
    assert not set(a) - set(c)
    assert {k for k in c if a.get(k) != c[k]} == {
        "MUON_LR", "LEARNING_RATE", "WARMUP_STEPS", "RESUME_WARMUP_STEPS",
        "LR_EXPONENTIAL_TAIL", "EXTENDED_GRADIENTS_FROM_STEP", "FREEZE_ENCODER_FROM",
        "MAX_STEPS",
    }
    assert Config.FREEZE_ENCODER_FROM == [220000, 285000, None]
    assert Config.EXTENDED_GRADIENTS_FROM_STEP == 220000
    assert not Config.ONE_LEVEL_GRADIENTS and Config.DIRTY_BACKPROP_THROUGH_ESTIMATE
    pl = PlZonkey()
    pl._trainer = SimpleNamespace(global_step=0, is_global_zero=True)
    for step, want in [(0, 1 / 1500), (100000, math.sqrt(.1)), (200000, .1),
                       (210000, math.sqrt(.001)), (220000, .01), (275000, .01), (300000, .01)]:
        pl.trainer.global_step = step
        assert pl._lr_factor() == pytest.approx(want)
    # Both a native and a weights-only resume continue the absolute schedule.
    for start_step in (220000, 275000):
        for offset in (0, start_step):
            pl._schedule_offset = offset
            pl._run_start_step = start_step - offset
            for elapsed, scale in ((0, 1 / 500), (499, 1.), (1100, 1.)):
                pl.trainer.global_step = pl._run_start_step + elapsed
                assert Config.MUON_LR * pl._lr_factor() == pytest.approx(scale * 1.5e-5)
                assert Config.LEARNING_RATE * pl._lr_factor() == pytest.approx(scale * 1e-6)


def test_cascade_is_absolute_and_preserves_intrinsic_freezes():
    Config.FREEZE_ENCODER_FROM = [20, 40, 60]
    Config.FREEZE_LEVELS_UNTIL = [22, 0, 0]
    Config.PARENT_TIME_TOKEN = True
    Config.COMPRESSOR_CONV = True
    pl = PlZonkey()
    m = pl.model
    for step, full, fixed in [(0, 1, 1), (20, 1, 1), (22, 0, 1), (39, 0, 1), (40, 1, 2), (60, 2, 3)]:
        pl._apply_level_freezing(step)
        assert m.token_embedding_layer.weight.requires_grad == (fixed == 0)
        for i, layer in enumerate(m.layers):
            assert layer.frozen == (i < full)
            assert not layer.compressor_cls_existence_probs.requires_grad
            assert layer.compressor_cls_emd.requires_grad == (i >= fixed)
            for module in (layer.segment_splitter, layer.local_feature_extractor, layer.compressor):
                assert any(p.requires_grad for p in module.parameters()) == (i >= fixed)
            for p in (layer.draft_queries, layer.bos_layer.weight, *layer.denoiser.parameters(),
                      *layer.decompressor.parameters(), *layer.time_embedding.parameters()):
                assert p.requires_grad == (i >= full)
        assert [p.requires_grad for p in m.parent_time_tokens] == [i >= full for i in range(2)]


@pytest.mark.parametrize("fast", [True, False])
def test_frozen_encoder_with_existing_momentum_and_both_emas(fast):
    Config.FAST_OPTIMIZER = fast
    pl = PlZonkey()
    opt = pl.configure_optimizers()["optimizer"]
    m = pl.model
    layer = m.layers[0]
    params = pl._ema_params()
    pl._apply_level_freezing(219999)
    assert m.token_embedding_layer.weight.requires_grad
    assert layer.compressor_cls_emd.requires_grad
    pl._ema_update()
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    opt.zero_grad()
    pl._apply_level_freezing(220000)
    assert not layer.frozen
    fixed = [(i, p, p.detach().clone()) for i, p in enumerate(params) if not p.requires_grad]
    assert not m.token_embedding_layer.weight.requires_grad
    assert not layer.compressor_cls_emd.requires_grad
    assert not any(p.requires_grad for p in layer.segment_splitter.parameters())
    assert all(p.requires_grad for p in m.layers[1].denoiser.parameters())
    batch = base._batch()
    codes, losses = m.forward(batch)
    assert not codes[0].requires_grad and codes[1].requires_grad
    total, _ = aggregate_leveled_losses(losses)
    total.backward()
    assert all(p.grad is None for _, p, _ in fixed)
    for module in (layer.denoiser, layer.decompressor, m.layers[1].compressor, m.layers[2].denoiser):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())
    before = layer.draft_queries.detach().clone()
    opt.step()
    pl._ema_update()
    assert not torch.equal(layer.draft_queries, before)
    assert all(torch.equal(p, w) and torch.equal(pl._ema[i], w)
               and torch.equal(pl._extra_emas[.999][i], w) for i, p, w in fixed)
    # Splits are sampled. Replay the draws to test the mapping, not the sample noise.
    assert torch.equal(codes[0], m.forward(base._batch())[0][0])
    assert len(pl._ema_params()) == len(params)


def test_direct_resume_at_higher_level_preserves_l1_negatives_and_decoder_training():
    Config.FREEZE_ENCODER_FROM = [None, 220000, None]
    pl = PlZonkey()
    pl._apply_level_freezing(224500)
    m = pl.model
    assert not any(p.requires_grad for p in m.layers[0].parameters())
    seen = []
    def capture(module, args, kwargs):
        seen.append(kwargs["fake_negatives"])
    hook = m.layers[1].register_forward_pre_hook(capture, with_kwargs=True)
    codes, losses = m.forward(base._batch())
    hook.remove()
    assert seen[0].shape == (8, Config.D_MODEL[1])
    assert m.layers[0]._edit_bank is not None
    assert not losses[0] and losses[1] and losses[2]
    assert not codes[0].requires_grad and not codes[1].requires_grad
    total, _ = aggregate_leveled_losses(losses)
    total.backward()
    assert torch.isfinite(total)
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in m.layers[1].denoiser.parameters())
    assert all(p.grad is None for p in m.layers[1].compressor.parameters())


@pytest.mark.parametrize("name,value", [
    ("FREEZE_ENCODER_FROM", [-1]), ("FREEZE_ENCODER_FROM", [False]),
    ("FREEZE_ENCODER_FROM", [1, 2, 3, 4]), ("EXTENDED_GRADIENTS_FROM_STEP", -10),
    ("LR_EXPONENTIAL_TAIL", {"end_step": 200000, "end_ratio": .01}),
])
def test_invalid_schedules_fail_at_start(name, value):
    setattr(Config, name, value)
    with pytest.raises(ValueError, match=name):
        PlZonkey()


def test_scratch_crosses_both_stages_and_native_resume_keeps_the_freeze(tmp_path):
    import pytorch_lightning as lightning
    from torch.utils.data import DataLoader

    Config.FREEZE_ENCODER_FROM = [1, 3, None]
    Config.EXTENDED_GRADIENTS_FROM_STEP = 1
    Config.LR_DECAY_STEPS = 1
    Config.LR_EXPONENTIAL_TAIL = {"end_step": 2, "end_ratio": .01}
    Config.WARMUP_STEPS = Config.RESUME_WARMUP_STEPS = 1
    Config.EMA_UPDATE_EVERY = 1
    Config.GRAD_ACCUMULATION_STEPS = 2
    data = DataLoader([base._batch() for _ in range(10)], batch_size=None)
    observed = []

    class Trace(lightning.Callback):
        def on_after_backward(self, trainer, model):
            a, b, c = model.model.layers
            assert all(layer.limit_gradients == (trainer.global_step < 1) for layer in (a, b, c))
            observed.append((trainer.global_step, a.compressor_cls_emd.requires_grad,
                             a.draft_queries.requires_grad, b.compressor_cls_emd.requires_grad,
                             b.draft_queries.requires_grad))

    def fit(steps, path=None):
        trainer = lightning.Trainer(accelerator="cpu", devices=1, default_root_dir=str(tmp_path),
                                    max_steps=steps, logger=False, enable_checkpointing=False,
                                    enable_model_summary=False, enable_progress_bar=False, callbacks=[Trace()])
        pl = PlZonkey()
        trainer.fit(pl, data, ckpt_path=path)
        return trainer, pl

    trainer, first = fit(2)
    path = str(tmp_path / "stage.ckpt")
    trainer.save_checkpoint(path)
    _, second = fit(4, path)
    want = [(0, True, True, True, True), (1, False, True, True, True),
            (2, False, True, True, True), (3, False, False, False, True)]
    assert observed == [row for row in want for _ in range(2)]
    assert torch.equal(first.model.token_embedding_layer.weight, second.model.token_embedding_layer.weight)
    assert torch.equal(first.model.layers[0].compressor_cls_emd, second.model.layers[0].compressor_cls_emd)
    assert not torch.equal(first.model.layers[1].draft_queries, second.model.layers[1].draft_queries)
    assert len(first._ema) == len(second._ema) == len(second._extra_emas[.999])
