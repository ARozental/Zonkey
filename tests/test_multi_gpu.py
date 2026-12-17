"""CPU checks for several GPUs in one machine (Config.NUM_GPUS), run as CPU processes:
the document sharding, the gradient averaging, and two processes training the stacked AR model
with per-layer gradient checkpointing (the setting torch's DistributedDataParallel cannot run),
writing checkpoints and resuming from one, and a one-device checkpoint continued on two.

Run: python tests/test_multi_gpu.py          (needs the Wikipedia cache the training uses)
"""
import json
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

try:                                         # the model code imports a SummaryWriter; none is needed here
    import tensorboard  # noqa: F401
except ImportError:
    class _NoWriter:
        def __init__(self, *a, **k): pass
        def __getattr__(self, name): return lambda *a, **k: None
    for _name, _attrs in (("tensorboard", {}), ("tensorboard.main", {}), ("torch.utils.tensorboard", {"SummaryWriter": _NoWriter})):
        _m = types.ModuleType(_name); _m.__dict__.update(_attrs); sys.modules[_name] = _m

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from configs.default_config import Config

TINY = dict(
    DEVICE="cpu", COMPILE_TRANSFORMER_STACKS=False, NUM_GPUS=2, BATCH_SIZE=3, NUM_WORKERS=0,
    D_MODEL=[32, 128, 256], TOKEN_EMBEDDING_SIZE=32, NUM_HEADS=[4, 4, 4], MAX_SEQ_LENGTHS=[12, 8, 8],
    MAX_DOC_LENGTHS=[96, 40, 20, 10], MAX_SEQUENCES_PER_BATCH=[200, 80, 40], NUM_UPWARD_LAYERS=[2, 1, 1],
    NUM_DENOISER_LAYERS=[2, 1, 1], DRIFTING_QUEUE_SIZE=[64, 64, 64], IDENTIFIABILITY_POOL=[32, 16, 16],
    INTERFACE_CONSISTENCY_SAMPLES=32, MINED_NEGATIVES_K=4,
    USE_GRADIENT_CHECKPOINTING=True, GRADIENT_CHECKPOINT_SCOPE="stack_layers",
    MAX_STEPS=8, SAVE_EVERY_N_STEPS=4, SAVE_LATEST_EVERY_N_STEPS=2, DDP_RESYNC_EVERY_N_STEPS=2,
    PRINT_EVERY_N_STEPS=6, DIAGNOSTICS_EVERY_N_STEPS=0, WARMUP_STEPS=2, RESUME_WARMUP_STEPS=2, RATE_PRICE_RAMP_STEPS=4,
)


def _worker(param_file, resume):
    """What scripts/train.py does, with the tensorboard stub above. Lightning starts this same
    command once more for rank 1."""
    import torch
    torch.set_float32_matmul_precision("high")
    for key, value in json.load(open(param_file)).items():
        if key in dir(Config):
            setattr(Config, key, value)
    from run_trainer import run_training
    run_training(types.SimpleNamespace(resume=resume, load_weights_only=False, calibrate=False))


def _average_worker(rank, tmp):
    """One of two processes: gradients that differ per rank, one parameter unused on rank 1."""
    import torch
    import torch.distributed as dist
    from models.zonkey import PlZonkey
    dist.init_process_group("gloo", init_method=f"file://{tmp}/group", rank=rank, world_size=2)

    class Holder:
        _world = staticmethod(PlZonkey._world)
        _select_ema_buffer = PlZonkey._select_ema_buffer
        model = torch.nn.Linear(3, 2)
    h = Holder()
    h.model.weight.grad = torch.full((2, 3), float(rank + 1))          # 1 on rank 0, 2 on rank 1
    h.model.bias.grad = torch.tensor([10.0, 20.0]) if rank == 0 else None
    PlZonkey._average_gradients(h)
    torch.save({"w": h.model.weight.grad, "b": h.model.bias.grad}, f"{tmp}/grad{rank}.pt")

    # Only rank zero has an EMA. Each worker must sample that same model, then
    # restore its own parameters, even if a sampler fails on just one worker.
    h._ema_params = lambda: list(h.model.parameters())
    h.use_ema = rank == 0
    h._ema = [torch.full_like(p, 7.) for p in h._ema_params()] if h.use_ema else None
    h.model.layers = [None, None]
    h.model.train()
    before = [p.detach().clone() for p in h._ema_params()]
    Config.SAMPLE_METRIC_SEED = 73

    def draw(level, n, seed):
        assert not h.model.training
        assert all((p == 7).all() for p in h._ema_params())
        if fail and rank == 1:
            raise RuntimeError("deliberate sampler failure on rank one")
        return {"": [str(seed)] * n, "_plain": [str(seed + 10)] * n}

    h._generation_texts = draw
    for fail in (False, True):
        with PlZonkey._ema_swapped(h, broadcast=True):
            draws = PlZonkey._distributed_generation(h, 2)
        if rank == 0 and not fail:
            assert draws[0][""] == ["73", "73", "75", "75"]
            assert draws[1]["_plain"] == ["84", "84", "86", "86"]
        else:
            assert draws is None
        assert h.model.training
        assert all(torch.equal(p, original) for p, original in zip(h._ema_params(), before))
    dist.destroy_process_group()


def test_sampler_shards_the_documents():
    import torch
    from data.wiki_chars import ShardedShuffleSampler
    n, world, batch = 1003, 3, 4
    shards = [ShardedShuffleSampler(n, world, r, batch, seed=7) for r in range(world)]
    lists = [list(s) for s in shards]
    assert len({len(x) for x in lists}) == 1 and len(lists[0]) % batch == 0 and len(lists[0]) == len(shards[0])
    flat = [i for x in lists for i in x]
    assert len(flat) == len(set(flat)) and max(flat) < n                 # disjoint between ranks
    assert len(flat) == (n // (world * batch)) * batch * world
    for s in shards:
        s.set_epoch(1)
    assert [list(s) for s in shards] != lists                            # a new order every epoch
    assert list(ShardedShuffleSampler(n, world, 0, batch, seed=8)) != lists[0]   # and every start of a run
    assert list(ShardedShuffleSampler(n, world, 0, batch, seed=7)) == lists[0]


def test_gradients_are_the_mean_over_ranks():
    import torch
    with tempfile.TemporaryDirectory() as tmp:
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--average", str(r), tmp]) for r in range(2)]
        assert [p.wait(timeout=300) for p in procs] == [0, 0]
        g = [torch.load(f"{tmp}/grad{r}.pt") for r in range(2)]
    for r in range(2):
        assert torch.allclose(g[r]["w"], torch.full((2, 3), 1.5)), g[r]["w"]
        assert torch.allclose(g[r]["b"], torch.tensor([5.0, 10.0])), g[r]["b"]     # the unused one counts as zero


def _train(tmp, params, resume=None, timeout=1500, env_extra=None):
    param_file = os.path.join(tmp, "params.json")
    json.dump(params, open(param_file, "w"))
    env = dict(os.environ, ZONKEY_CKPT_DIR=os.path.join(tmp, "ckpt"), ZONKEY_TB_DIR=os.path.join(tmp, "tb"), ZONKEY_NO_TB_SERVER="1")
    for key in ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "ZONKEY_RUN_ID", "ZONKEY_DATA_SEED",
                "ZONKEY_EXPECT_FIRST_BATCH", "ZONKEY_ALLOW_DATA_MISMATCH", "ZONKEY_NEW_DATA_ORDER"):
        env.pop(key, None)
    env.update(env_extra or {})
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", param_file] + ([resume] if resume else [])
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return out.returncode, out.stdout + out.stderr


def _spreads(log):
    """The parameter differences the ranks report at every resync (the line can follow the progress bar)."""
    return [float(line.rsplit(":", 1)[1]) for line in log.splitlines() if "ddp: step" in line]


def test_two_processes_train_checkpoint_and_resume():
    params = json.load(open(os.path.join(ROOT, "configs", "overhaul_l3_stacked_ar.json")))
    params.update(TINY)
    params.update(SAMPLE_METRIC_ALL_RANKS=True, SAMPLE_METRIC_SAMPLES=2, SAMPLE_STEPS=[2, 2, 2])
    with tempfile.TemporaryDirectory() as tmp:
        code, log = _train(tmp, params)
        assert code == 0, log[-6000:]
        assert "rank 0 of 2" in log and "rank 1 of 2" in log, log[-3000:]
        spreads = _spreads(log)
        assert len(spreads) == 4, log[-3000:]                         # steps 2, 4, 6, 8
        # Two ranks, different documents, independent optimizer steps: the same parameters.
        assert max(spreads) < 1e-5, spreads
        runs = os.listdir(os.path.join(tmp, "ckpt"))
        assert len(runs) == 1, runs                                   # one run directory for both ranks
        files = sorted(os.listdir(os.path.join(tmp, "ckpt", runs[0])))
        assert "latest.ckpt" in files and sum(f.startswith("epoch=") for f in files) == 2, files
        assert "AR level 1" in log                                    # rank 0 printed the samples at step 6
        assert "4 samples of level 2" in log, log[-3000:]
        latest = os.path.join(tmp, "ckpt", runs[0], "latest.ckpt")
        import torch
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        assert int(ck["global_step"]) == 8 and ck.get("ema_state") is not None

        params["MAX_STEPS"] = 12
        code, log2 = _train(tmp, params, resume=latest)
        assert code == 0, log2[-6000:]
        spreads2 = _spreads(log2)
        assert len(spreads2) == 2 and max(spreads2) < 1e-5, (spreads2, log2[-3000:])   # steps 10 and 12

    # A checkpoint of a run on ONE device continues on two (e.g. a run moved to a larger machine).
    # Its position names other documents there (steps of 3 documents, now of 6): the move has
    # to be asked for, and then reads a new order.
    with tempfile.TemporaryDirectory() as tmp:
        single = dict(params, NUM_GPUS=1, MAX_STEPS=4)
        code, log = _train(tmp, single)
        assert code == 0 and not _spreads(log), log[-6000:]
        assert "Data order: seed" in log, log[-3000:]                 # one device reads a seeded order too
        run = os.listdir(os.path.join(tmp, "ckpt"))[0]
        latest = os.path.join(tmp, "ckpt", run, "latest.ckpt")
        code, refused = _train(tmp, dict(params, MAX_STEPS=8), resume=latest)
        assert code != 0 and "ZONKEY_ALLOW_DATA_MISMATCH" in refused, refused[-3000:]
        code, log3 = _train(tmp, dict(params, MAX_STEPS=8), resume=latest, env_extra={"ZONKEY_ALLOW_DATA_MISMATCH": "1"})
        assert code == 0, log3[-6000:]
        spreads3 = _spreads(log3)
        assert len(spreads3) == 2 and max(spreads3) < 1e-5, (spreads3, log3[-3000:])   # steps 6 and 8
    return spreads, spreads2


def test_one_device_resume_reads_its_order_and_accumulates_whole_steps():
    """One device, restored in the middle of an epoch: the seeded order continues at the
    checkpoint's position, a wrong launch fingerprint is refused, and with gradient
    accumulation every optimizer step holds GRAD_ACCUMULATION_STEPS microbatches, the first
    one after the restore too (the restored batch index is odd here)."""
    import torch
    from data.wiki_chars import ShardedShuffleSampler
    params = json.load(open(os.path.join(ROOT, "configs", "overhaul_l3_stacked_ar.json")))
    params.update(TINY)
    params.update(NUM_GPUS=1, MAX_STEPS=3, SAVE_LATEST_EVERY_N_STEPS=1, SAVE_EVERY_N_STEPS=100, PRINT_EVERY_N_STEPS=1000,
                  GRAD_ACCUMULATION_STEPS=1, AUX_DECODE_SHARE=[0.5, 0.5, 0.5])
    with tempfile.TemporaryDirectory() as tmp:
        code, log = _train(tmp, params)
        assert code == 0, log[-6000:]
        run = os.listdir(os.path.join(tmp, "ckpt"))[0]
        latest = os.path.join(tmp, "ckpt", run, "latest.ckpt")
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        state = ck["data_state"]
        progress = ck["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"]
        assert int(ck["global_step"]) == 3 and progress["processed"] == 3
        assert state["seed"] is not None and state["global_batch"] == 3 and state["consumed_batches"] == 3
        first = ShardedShuffleSampler(state["num_documents"], 1, 0, 3, state["seed"], start_epoch=state["epoch"],
                                      start_batch=3).first_step_fingerprint()
        again = dict(params, MAX_STEPS=5, GRAD_ACCUMULATION_STEPS=2)
        # a launch check that names other documents is refused on one device as on eight
        code, refused = _train(tmp, again, resume=latest, env_extra={"ZONKEY_EXPECT_FIRST_BATCH": "0123456789abcdef"})
        assert code != 0 and "ZONKEY_EXPECT_FIRST_BATCH" in refused, refused[-3000:]
        code, log2 = _train(tmp, again, resume=latest, env_extra={"ZONKEY_EXPECT_FIRST_BATCH": "3:" + first})
        assert code == 0, log2[-6000:]
        assert f"the first step reads documents {first}" in log2, log2[-3000:]
        new = [r for r in sorted(os.listdir(os.path.join(tmp, "ckpt")))
               if r != run and os.path.exists(os.path.join(tmp, "ckpt", r, "latest.ckpt"))]
        assert len(new) == 1, new                                     # the refused start wrote nothing
        ck2 = torch.load(os.path.join(tmp, "ckpt", new[0], "latest.ckpt"), map_location="cpu", weights_only=False)
        processed = ck2["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"]["processed"]
        # two optimizer steps of two microbatches each: 3 + 4 (stepping on the batch index it was 3 + 3)
        assert int(ck2["global_step"]) == 5 and processed == 7, (ck2["global_step"], processed)
        assert ck2["data_state"]["consumed_batches"] == 7 and ck2["data_state"]["seed"] == state["seed"]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif len(sys.argv) > 1 and sys.argv[1] == "--average":
        _average_worker(int(sys.argv[2]), sys.argv[3])
    else:
        test_sampler_shards_the_documents()
        test_gradients_are_the_mean_over_ranks()
        spreads, spreads2 = test_two_processes_train_checkpoint_and_resume()
        print("ok (largest parameter difference between two ranks at steps 2-8: %s; after the resume: %s)"
              % (", ".join("%.1e" % x for x in spreads), ", ".join("%.1e" % x for x in spreads2)))
        test_one_device_resume_reads_its_order_and_accumulates_whole_steps()
        print("ok (one device: seeded order continued, wrong launch fingerprint refused, whole accumulation steps after a restore)")
