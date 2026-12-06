"""The isotropy term (Config.ISOTROPY_WEIGHT, utils/helper_functions.compute_isotropy_loss)."""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helper_functions import compute_isotropy_loss


def _unit(n, d, gen):
    return F.normalize(torch.randn(n, d, generator=gen), dim=-1)


def test_directions_of_known_clouds():
    g = torch.Generator().manual_seed(0)
    D = 64
    # every direction used alike: D directions, loss 0
    loss, dirs = compute_isotropy_loss(_unit(4000, D, g))
    assert abs(float(dirs) - D) < 0.05 * D, float(dirs)
    assert abs(float(loss)) < 0.05, float(loss)
    # a k-dimensional subspace: k directions
    k = 8
    z = torch.zeros(4000, D)
    z[:, :k] = _unit(4000, k, g)
    loss, dirs = compute_isotropy_loss(z)
    assert abs(float(dirs) - k) < 0.05 * k, float(dirs)
    assert abs(float(loss) - math.log(D / k)) < 0.05, float(loss)
    # one direction: 1, loss log D
    z = torch.ones(50, D) + 1e-4 * torch.randn(50, D, generator=g)
    loss, dirs = compute_isotropy_loss(z)
    assert abs(float(dirs) - 1.0) < 1e-3 and abs(float(loss) - math.log(D)) < 1e-3


def test_not_capped_by_the_batch():
    # 20 codes in 512 dimensions: the Gram matrix of the batch has rank < 20, the pair estimate
    # with a queue of the same cloud still reads the cloud's dimension.
    g = torch.Generator().manual_seed(1)
    D = 512
    queue = _unit(4096, D, g)
    _, dirs = compute_isotropy_loss(_unit(20, D, g), memory_queue=queue,
                                    memory_valid=torch.ones(4096, dtype=torch.bool))
    assert 0.8 * D < float(dirs) < 1.25 * D, float(dirs)


def test_unfilled_queue_rows_do_not_count():
    g = torch.Generator().manual_seed(2)
    D = 32
    z = _unit(300, D, g)
    queue = torch.zeros(500, D)
    queue[:200] = _unit(200, D, g)
    valid = queue.abs().amax(-1) > 0
    a = compute_isotropy_loss(z, memory_queue=queue, memory_valid=valid)[0]
    b = compute_isotropy_loss(z, memory_queue=queue[:200], memory_valid=valid[:200])[0]
    assert abs(float(a) - float(b)) < 1e-5


def test_a_repeated_text_weighs_once():
    g = torch.Generator().manual_seed(3)
    D = 48
    base = _unit(400, D, g)
    ids = torch.arange(400)
    ref = float(compute_isotropy_loss(base, content_ids=ids)[1])
    # text 0 occurs 300 more times (slightly different codes, as one word in several contexts)
    extra = F.normalize(base[:1] + 0.05 * torch.randn(300, D, generator=g), dim=-1)
    z = torch.cat([base, extra])
    with_ids = float(compute_isotropy_loss(z, content_ids=torch.cat([ids, torch.zeros(300, dtype=torch.long)]))[1])
    no_ids = float(compute_isotropy_loss(z)[1])
    assert abs(with_ids - ref) < 0.05 * ref, (with_ids, ref)       # weighted: unchanged
    assert no_ids < 0.5 * ref, (no_ids, ref)                        # unweighted: the repeats dominate
    # the same holds when the repeats sit in the queue
    q = float(compute_isotropy_loss(base, memory_queue=extra, memory_valid=torch.ones(300, dtype=torch.bool),
                                    content_ids=ids, memory_ids=torch.zeros(300, dtype=torch.long))[1])
    assert abs(q - ref) < 0.05 * ref, (q, ref)
    # ids < 0 mean "no id": such rows are all distinct
    neg = float(compute_isotropy_loss(base, content_ids=torch.full((400,), -1))[1])
    assert abs(neg - float(compute_isotropy_loss(base)[1])) < 1e-4


def test_gradient_reaches_the_batch_only_and_spreads_it():
    g = torch.Generator().manual_seed(4)
    D = 32
    raw = torch.zeros(200, D)
    raw[:, :4] = torch.randn(200, 4, generator=g)
    raw = (raw + 0.05 * torch.randn(200, D, generator=g)).requires_grad_(True)
    queue = F.normalize(raw.detach()[:100].clone(), dim=-1).requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.05)
    first = None
    for _ in range(100):
        loss, dirs = compute_isotropy_loss(raw, memory_queue=queue, memory_valid=torch.ones(100, dtype=torch.bool))
        if first is None:
            first = float(dirs)
            (g_raw, g_q) = torch.autograd.grad(loss, [raw, queue], allow_unused=True, retain_graph=True)
            assert g_raw is not None and float(g_raw.abs().sum()) > 0
            assert g_q is None or float(g_q.abs().sum()) == 0.0
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(dirs) > 1.5 * first, (first, float(dirs))
    assert not dirs.requires_grad


def test_three_dimensional_codes_are_flattened():
    g = torch.Generator().manual_seed(5)
    z = torch.randn(300, 4, 16, generator=g)          # [windows, CV, d] as the layer passes them
    a = compute_isotropy_loss(z)[0]
    b = compute_isotropy_loss(z.reshape(300, 64))[0]
    assert abs(float(a) - float(b)) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
