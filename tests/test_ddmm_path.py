"""CPU checks for the DDMM path term (Config.DDMM_PATH_WEIGHT): the March-June 2026 objective, in
which a share of the DDMM pass's reconstruction loss scores the answer against the path from the
previous (noisier) estimate to the truth.

Run: python tests/test_ddmm_path.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default_config import Config

Config.DEVICE = "cpu"
Config.COMPILE_TRANSFORMER_STACKS = False

import torch
import torch.nn.functional as F

from losses.reconstruction import calculate_reconstruction_loss, calculate_token_loss


class _Table:
    def __init__(self, weight):
        self.weight = weight


def _level0_inputs(seed=0, B=6, L=9, D=16, V=40):
    torch.manual_seed(seed)
    table = _Table(torch.randn(V, D) * 1.3)
    tokens = torch.randint(0, V, (B, L))
    answer = torch.randn(B, L, D, requires_grad=True)
    previous = F.normalize(torch.randn(B, L, D), dim=-1) * math.sqrt(D)
    share = torch.rand(B, L)
    return table, tokens, answer, previous, share


def test_level0_weight_zero_is_the_loss_of_today():
    table, tokens, answer, previous, share = _level0_inputs()
    noise = torch.rand(answer.shape[0]); sw = torch.rand(answer.shape[0])
    base, _ = calculate_token_loss(tokens, answer, share, table, noise_level=noise, regression_power=4.0, sample_weight=sw)
    off, _ = calculate_token_loss(tokens, answer, share, table, previous_denoised=previous, path_weight=0.0,
                                  noise_level=noise, regression_power=4.0, sample_weight=sw)
    assert torch.equal(base, off), (float(base), float(off))
    print("level 0: weight 0 gives exactly the loss of today (%.6f)" % float(base))


def test_level0_path_term_is_the_one_of_march_to_june():
    """The old stand-alone branch (previous_denoised without path_weight) is still in the file; the new
    term, without sample weights and regression blend, must give the same numbers."""
    table, tokens, answer, previous, share = _level0_inputs(1)
    for ratio in (0.85, 0.0, 0.5):
        old, _ = calculate_token_loss(tokens, answer, share, table, previous_denoised=previous, full_reconstruction_ratio=ratio)
        new, _ = calculate_token_loss(tokens, answer, share, table, previous_denoised=previous, path_weight=1.0 - ratio)
        assert abs(float(old) - float(new)) < 1e-5 * max(1.0, abs(float(old))), (ratio, float(old), float(new))
    progress = {}
    calculate_token_loss(tokens, answer, share, table, previous_denoised=previous, path_weight=0.15, metric_out=progress)
    direct, _ = calculate_token_loss(tokens, answer, share, table)
    assert abs(float(progress["value"]) - float(direct)) < 1e-6, "the progress metric stays the direct term"
    assert "path_ce" in progress and 0.0 <= float(progress["path_t"]) <= 1.0
    print("level 0: the path term equals the old objective at ratios 0.85, 0 and 0.5; the progress metric is the direct term")


def test_level0_path_term_scores_the_direction_of_the_move():
    torch.manual_seed(2)
    D, V = 24, 30
    table = _Table(F.normalize(torch.randn(V, D), dim=-1) * math.sqrt(D))
    true_id = 7
    target = F.normalize(table.weight[true_id], dim=-1)
    side = torch.randn(D); side = F.normalize(side - (side @ target) * target, dim=-1)
    other = torch.randn(D); other = F.normalize(other - (other @ target) * target - (other @ side) * side, dim=-1)
    alpha = math.radians(50.0)
    previous = (math.cos(alpha) * target + math.sin(alpha) * side) * math.sqrt(D)

    def path(a_deg, b_deg=0.0):
        a, b = math.radians(a_deg), math.radians(b_deg)
        d = math.hypot(a, b)
        y = target if d < 1e-9 else math.cos(d) * target + math.sin(d) * (a * side + b * other) / d
        out, _ = calculate_token_loss(torch.tensor([[true_id]]), (y * math.sqrt(D)).view(1, 1, D), torch.ones(1, 1), table,
                                      previous_denoised=previous.view(1, 1, D), path_weight=1.0)
        return float(out)
    on_the_way = [path(a) for a in (5.0, 15.0, 22.0, 40.0)]        # (not the exact midpoint, see the higher-level test)
    assert max(on_the_way) < 0.05, on_the_way
    assert abs(path(50.0) - math.log(V)) < 1e-3 and abs(path(60.0) - math.log(V)) < 1e-3, (path(50.0), path(60.0))
    assert path(22.0, 10.0) > path(22.0) + 0.1 and path(22.0, 20.0) > path(22.0, 10.0), (path(22.0), path(22.0, 10.0), path(22.0, 20.0))
    print("level 0: about zero on the way to the truth (max %.4f), log V at the previous answer and behind it, "
          "rising off the line (%.2f at 10 deg, %.2f at 20 deg)" % (max(on_the_way), path(22.0, 10.0), path(22.0, 20.0)))


def _level1_inputs(seed=0, B=5, L=7, D=24):
    torch.manual_seed(seed)
    target = F.normalize(torch.randn(B, L, D), dim=-1) * 3.0
    previous = F.normalize(target + 1.2 * torch.randn(B, L, D), dim=-1) * 3.0
    answer = (F.normalize(target + 0.6 * torch.randn(B, L, D), dim=-1) * 3.0).requires_grad_(True)
    real = torch.ones(B, L); share = torch.rand(B, L)
    return answer, real, target, previous, share


def test_higher_level_weight_zero_is_the_loss_of_today():
    answer, real, target, previous, share = _level1_inputs()
    noise = torch.rand(answer.shape[0])
    torch.manual_seed(11)
    base, _ = calculate_reconstruction_loss(answer, real, target, share, noise_level=noise, regression_power=4.0)
    torch.manual_seed(11)
    off, _ = calculate_reconstruction_loss(answer, real, target, share, previous_denoised=previous, path_weight=0.0,
                                           noise_level=noise, regression_power=4.0)
    assert torch.equal(base, off), (float(base), float(off))
    print("levels >= 1: weight 0 gives exactly the loss of today (%.6f)" % float(base))


def test_higher_level_path_term_scores_the_direction_of_the_move():
    _, real, target, previous, share = _level1_inputs(3)
    B, L, D = target.shape
    t_u, p_u = F.normalize(target, dim=-1), F.normalize(previous, dim=-1)

    def path_of(answer):
        progress = {}
        torch.manual_seed(5)
        calculate_reconstruction_loss(answer, real, target, share, previous_denoised=previous, path_weight=1.0, metric_out=progress)
        return float(progress["path_ce"]), float(progress["path_t"])
    omega = torch.acos((p_u * t_u).sum(-1, keepdim=True).clamp(-1, 1))
    # On the arc, 40% of the way. (Not the exact midpoint: the helper that finds the window's fraction
    # weights positions by |answer . (truth - previous)|, which is zero there for unit vectors.)
    half = (torch.sin(0.6 * omega) * p_u + torch.sin(0.4 * omega) * t_u) / torch.sin(omega) * 3.0
    on_arc, t_half = path_of(half)
    at_previous, t_prev = path_of(previous.clone())
    torch.manual_seed(4)
    wrong = torch.randn(B, L, D)
    wrong = F.normalize(wrong - (wrong * t_u).sum(-1, keepdim=True) * t_u, dim=-1)
    off_arc, _ = path_of(F.normalize(F.normalize(half, dim=-1) + 0.35 * wrong, dim=-1) * 3.0)
    at_truth, t_truth = path_of(target.clone())
    k = 63                                                            # sampled negatives
    assert on_arc < 0.05 and at_truth < 0.05, (on_arc, at_truth)
    # As at level 0: every candidate is seen from this slot's previous answer, so the previous answer
    # again tells the candidates apart no better than chance.
    assert abs(at_previous - math.log(1 + k)) < 0.05 and t_prev < 1e-3, (at_previous, t_prev)
    assert off_arc > on_arc + 0.02, (off_arc, on_arc)
    assert 0.3 < t_half < 0.5 and t_truth > 0.999, (t_half, t_truth)
    answer = (half + 0.2 * torch.randn(B, L, D)).requires_grad_(True)
    torch.manual_seed(5)
    loss, _ = calculate_reconstruction_loss(answer, real, target, share, previous_denoised=previous, path_weight=0.15,
                                            noise_level=torch.rand(B), regression_power=4.0, sample_weight=torch.rand(B))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(answer.grad).all() and float(answer.grad.abs().sum()) > 0
    print("levels >= 1: %.4f on the arc, %.4f at the truth, %.2f at the previous answer (log 64 = %.2f, as at level 0), %.3f off the arc; "
          "gradient finite" % (on_arc, at_truth, at_previous, math.log(1 + k), off_arc))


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
    Config.FM_PASS, Config.DIRTY_TRUE_CODE_PROB, Config.DIRTY_FLOW_LOSS = False, 0.5, True


def _training_forward(path_weight, seed=5):
    from models.zonkey import Zonkey, aggregate_leveled_losses
    _three_level_config()
    if path_weight is None:
        if hasattr(Config, "DDMM_PATH_WEIGHT"):
            Config.DDMM_PATH_WEIGHT = 0.0
    else:
        Config.DDMM_PATH_WEIGHT = path_weight
    torch.manual_seed(seed)
    m = Zonkey()
    m.train()
    torch.manual_seed(seed)
    texts = torch.randint(2, Config.TOKENIZER_VOCAB_SIZE_CHARS, (4, Config.MAX_DOC_LENGTHS[0]))
    _, leveled = m.forward({"full_texts": texts})
    total, _ = aggregate_leveled_losses(leveled)
    Config.DDMM_PATH_WEIGHT = 0.0
    return m, total, leveled


def test_whole_model_with_the_switch_off_and_on():
    _, base, lev0 = _training_forward(None)
    _, zeros, _ = _training_forward([0.0, 0.0, 0.0])
    assert torch.equal(base, zeros), (float(base), float(zeros))
    assert not any("metric_dirty_path_ce" in l for l in lev0), "no path metric when the switch is off"
    m, on, lev = _training_forward([0.15, 0.15, 0.15])
    assert torch.isfinite(on), float(on)
    for level, losses in enumerate(lev):
        assert float(losses["dirty_reconstruction_loss"]) != float(lev0[level]["dirty_reconstruction_loss"]), level
        assert "metric_dirty_path_ce" in losses and "metric_dirty_path_t" in losses, (level, sorted(losses))
        assert torch.isfinite(losses["metric_dirty_path_ce"]) and 0.0 <= float(losses["metric_dirty_path_t"]) <= 1.0
    for a, b in zip(lev0, lev):                                       # only the DDMM pass's reconstruction term moves
        for key in a:
            if key.startswith("metric_") or key == "dirty_reconstruction_loss":
                continue
            assert torch.allclose(a[key].float(), b[key].float(), atol=1e-6), (key, float(a[key]), float(b[key]))
    on.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    print("whole model: switch off = today's total loss exactly; on: only the DDMM pass's reconstruction term moves (%s -> %s), "
          "path term per level %s, gradients finite" % (
              ["%.4f" % float(l["dirty_reconstruction_loss"]) for l in lev0], ["%.4f" % float(l["dirty_reconstruction_loss"]) for l in lev],
              ["%.3f" % float(l["metric_dirty_path_ce"]) for l in lev]))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
