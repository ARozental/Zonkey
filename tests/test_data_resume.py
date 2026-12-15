"""The document order of a restored multi-GPU run (data/wiki_chars.py). CPU only, no dataset.

A run that restores a checkpoint's trainer state must continue the epoch's order behind the
batches it had taken. The numbers are the 8-GPU run's: 6,087,423 articles, 8 x 16 documents per
step, seed 3499666732, restored at step 200,000 = epoch 4, 9,772 batches taken. The fingerprints
are the first 16 hex digits of SHA-256 over the 128 document indices of a step, in the order's
own sequence (before the split by rank), as little-endian int64.

Run: python tests/test_data_resume.py   (or with pytest)
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from data.wiki_chars import ShardedShuffleSampler, check_expected_first_batch, resume_data_position

N, SEED, WORLD, BATCH = 6_087_423, 3499666732, 8, 16
PER_EPOCH = N // (WORLD * BATCH)            # 47,557 steps
FINGERPRINTS = {
    (0, 0): "17fe86b5d10ec4e0",             # where the restart of 2026-12-15 wrongly began
    (4, 9771): "6ddd41495353cd7e",
    (4, 9772): "4bacb2126dce9ca3",          # the first step after step 200,000
    (4, 9773): "25d323a157139cb7",
    (4, 9774): "4109f4cd4c7de69c",
    (4, 12272): "3b2fb30ca83acc54",
    (4, 14772): "05094ca3b006090c",
    (4, 47556): "e4a85d501de13394",         # the last step of epoch 4
    (5, 0): "726e253b855e20df",
}
CHECKPOINT_200K = {
    "epoch": 4, "global_step": 200000,
    "loops": {"fit_loop": {"epoch_loop.batch_progress": {
        "total": {"ready": 200000, "completed": 199999, "started": 200000, "processed": 200000},
        "current": {"ready": 9772, "completed": 9771, "started": 9772, "processed": 9772}}}},
}


def _fingerprint(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()[:16]


def _samplers(start_epoch=0, start_batch=0):
    return [ShardedShuffleSampler(N, WORLD, rank, BATCH, SEED, start_epoch=start_epoch, start_batch=start_batch)
            for rank in range(WORLD)]


def _steps(samplers):
    """Every rank's documents, regrouped into steps in the order's own sequence: [steps, 128]."""
    per_rank = torch.tensor([list(iter(s)) for s in samplers])               # [world, n]
    steps = per_rank.shape[1] // BATCH
    return per_rank.view(WORLD, steps, BATCH).permute(1, 2, 0).reshape(steps, BATCH * WORLD)


def test_fresh_start_reads_the_order_from_its_beginning():
    samplers = _samplers()
    steps = _steps(samplers)
    assert steps.shape[0] == PER_EPOCH == 47557
    assert _fingerprint(steps[0]) == FINGERPRINTS[(0, 0)]
    # the same documents per rank as before the resume position existed
    generator = torch.Generator()
    generator.manual_seed(SEED)
    order = torch.randperm(N, generator=generator)
    for rank in (0, 5):
        assert list(iter(samplers[rank])) == order[: PER_EPOCH * BATCH * WORLD][rank::WORLD].tolist()
    print("fresh start: the order begins at its first step, per-rank documents unchanged")


def test_restored_run_continues_behind_the_steps_it_took():
    samplers = _samplers(start_epoch=4, start_batch=9772)
    assert all(len(s) == PER_EPOCH * BATCH for s in samplers), "len() stays the whole epoch for Lightning's counters"
    assert samplers[3].first_step_fingerprint() == FINGERPRINTS[(4, 9772)], "the launch check's value, the same on every rank"
    steps = _steps(samplers)
    assert steps.shape[0] == PER_EPOCH - 9772 == 37785, "exactly the steps epoch 4 still owes"
    for k, batch in enumerate((9772, 9773, 9774)):
        assert _fingerprint(steps[k]) == FINGERPRINTS[(4, batch)]
    assert _fingerprint(steps[12272 - 9772]) == FINGERPRINTS[(4, 12272)]
    assert _fingerprint(steps[14772 - 9772]) == FINGERPRINTS[(4, 14772)]
    assert _fingerprint(steps[-1]) == FINGERPRINTS[(4, 47556)]
    assert _fingerprint(steps[0]) != FINGERPRINTS[(0, 0)]
    # Lightning calls set_epoch with the restored epoch before the epoch's first step: nothing moves
    for s in samplers:
        s.set_epoch(4)
    assert _fingerprint(_steps(samplers)[0]) == FINGERPRINTS[(4, 9772)]
    # the next epoch starts at its beginning and is whole
    for s in samplers:
        s.set_epoch(5)
    nxt = _steps(samplers)
    assert nxt.shape[0] == PER_EPOCH and _fingerprint(nxt[0]) == FINGERPRINTS[(5, 0)]
    print("restored at 200,000: steps 9,772.. of epoch 4 (37,785 left), epoch 5 from its first step")


def test_uninterrupted_and_restored_orders_are_the_same_documents():
    whole = _samplers(start_epoch=4)
    full = _steps(whole)
    assert _fingerprint(full[9771]) == FINGERPRINTS[(4, 9771)]
    part = _steps(_samplers(start_epoch=4, start_batch=9772))
    assert torch.equal(full[9772:], part)
    # a second interruption later in the same epoch: the position is absolute, nothing is skipped twice
    later = _steps(_samplers(start_epoch=4, start_batch=12272))
    assert torch.equal(full[12272:], later) and _fingerprint(later[0]) == FINGERPRINTS[(4, 12272)]
    print("restored order == the uninterrupted order's remainder, also after a second interruption")


def test_position_and_seed_from_a_checkpoint():
    # an old checkpoint records no order: without the run's seed it cannot be continued
    try:
        resume_data_position(CHECKPOINT_200K, N, WORLD * BATCH, None)
        raise AssertionError("no recorded order and no seed must be refused")
    except RuntimeError:
        pass
    os.environ["ZONKEY_NEW_DATA_ORDER"] = "1"
    try:
        seed, epoch, batch, note = resume_data_position(CHECKPOINT_200K, N, WORLD * BATCH, None)
        assert (seed, epoch, batch) == (None, 4, 9772) and "NEW document order" in note
    finally:
        del os.environ["ZONKEY_NEW_DATA_ORDER"]
    seed, epoch, batch, note = resume_data_position(CHECKPOINT_200K, N, WORLD * BATCH, SEED)
    assert (seed, epoch, batch) == (SEED, 4, 9772)
    # a checkpoint that records a run without a seeded order: a new one starts
    single = dict(CHECKPOINT_200K, data_state={"seed": None, "epoch": 4, "consumed_batches": 9772})
    seed, epoch, batch, note = resume_data_position(single, N, WORLD * BATCH, None)
    assert (seed, epoch, batch) == (None, 4, 9772) and "no seeded order" in note
    # a checkpoint written by this code records the order: the seed comes back without the environment
    state = _samplers(start_epoch=4, start_batch=9772)[0].state(epoch=4, consumed_batches=14772)
    assert state["batches_per_epoch"] == PER_EPOCH and state["global_batch"] == WORLD * BATCH
    later = dict(CHECKPOINT_200K, data_state=state)
    later["loops"] = {"fit_loop": {"epoch_loop.batch_progress": {"current": {"processed": 14772}}}}
    assert resume_data_position(later, N, WORLD * BATCH, None)[:3] == (SEED, 4, 14772)
    # without Lightning's counters the recorded position is used; without both, the step count
    assert resume_data_position({"epoch": 4, "data_state": state}, N, WORLD * BATCH, None)[:3] == (SEED, 4, 14772)
    assert resume_data_position({"epoch": 4, "global_step": 200000}, N, WORLD * BATCH, SEED)[:3] == (SEED, 4, 9772)
    # an explicit other seed is a deliberate new order, and says so
    assert "NEW document order" in resume_data_position(later, N, WORLD * BATCH, SEED + 1)[3]
    # another batch geometry does not name the same documents
    try:
        resume_data_position(later, N, 4 * BATCH, None)
        raise AssertionError("a different global batch must be rejected")
    except RuntimeError:
        pass
    os.environ["ZONKEY_ALLOW_DATA_MISMATCH"] = "1"
    try:
        assert resume_data_position(later, N, 4 * BATCH, None)[1] == 4
    finally:
        del os.environ["ZONKEY_ALLOW_DATA_MISMATCH"]
    # other documents (another language, another cut) are refused too; another fingerprint of the
    # same data only warns
    here = {"wiki_lang": "20231101.en", "encoding": "utf8", "max_doc_length": 2048, "chunk_long_docs": False, "fingerprint": "a"}
    recorded = dict(later, data_state=dict(state, identity=here))
    assert resume_data_position(recorded, N, WORLD * BATCH, None, identity=dict(here, fingerprint="b"))[:3] == (SEED, 4, 14772)
    for key, other in (("wiki_lang", "20231101.de"), ("max_doc_length", 1024), ("chunk_long_docs", True)):
        try:
            resume_data_position(recorded, N, WORLD * BATCH, None, identity=dict(here, **{key: other}))
            raise AssertionError(f"another {key} must be refused")
        except RuntimeError:
            pass
    # written exactly at the end of an epoch: the next epoch starts
    done = {"epoch": 4, "loops": {"fit_loop": {"epoch_loop.batch_progress": {"current": {"processed": PER_EPOCH}}}}}
    assert resume_data_position(done, N, WORLD * BATCH, SEED)[1:3] == (5, 0)
    print("position = Lightning's epoch and processed count; seed = environment, else the checkpoint's")


def test_one_device_reads_the_same_kind_of_order():
    """One device is a world of one rank: a seeded order, a position, a fingerprint, as on eight."""
    one = ShardedShuffleSampler(N, 1, 0, BATCH, SEED, start_epoch=4, start_batch=9772)
    assert one.global_batch == BATCH and one.batches_per_epoch == N // BATCH and len(one) == (N // BATCH) * BATCH
    generator = torch.Generator()
    generator.manual_seed(SEED + 4)
    order = torch.randperm(N, generator=generator)
    documents = list(iter(one))
    assert documents[:BATCH] == order[9772 * BATCH: 9773 * BATCH].tolist()
    assert len(documents) == (N // BATCH - 9772) * BATCH
    assert one.first_step_fingerprint() == _fingerprint(documents[:BATCH])
    assert check_expected_first_batch(one.first_step_fingerprint(), 200000, expected="200000:" + one.first_step_fingerprint()) is None
    # its checkpoints record the order, and a run of another size is told that the position
    # names other documents instead of being given a new order silently
    state = one.state(epoch=4, consumed_batches=9780)
    assert state["global_batch"] == BATCH and state["seed"] == SEED
    recorded = {"epoch": 4, "data_state": state,
                "loops": {"fit_loop": {"epoch_loop.batch_progress": {"current": {"processed": 9780}}}}}
    assert resume_data_position(recorded, N, BATCH, None)[:3] == (SEED, 4, 9780)
    try:
        resume_data_position(recorded, N, WORLD * BATCH, None)
        raise AssertionError("a run of another size must be refused")
    except RuntimeError:
        pass
    print("one device: the same seeded order, position, fingerprint and record as several")


def test_launch_check_names_its_step():
    first = FINGERPRINTS[(4, 9772)]
    os.environ.pop("ZONKEY_EXPECT_FIRST_BATCH", None)
    assert check_expected_first_batch(first, 200000) is None                       # nothing expected
    # a bare fingerprint is compared at every start
    assert check_expected_first_batch(first, 200000, expected=first) is None
    for step in (200000, 211000):
        try:
            check_expected_first_batch(FINGERPRINTS[(4, 9773)], step, expected=first)
            raise AssertionError("other documents must be refused")
        except RuntimeError:
            pass
    # with its step it holds for the start from that checkpoint only: a restart from a later
    # checkpoint is not refused by the first launch's value
    named = "200000:" + first
    assert check_expected_first_batch(first, 200000, expected=named) is None
    note = check_expected_first_batch("80ed633dd92780e5", 210000, expected=named)
    assert note and "not compared" in note
    try:
        check_expected_first_batch(FINGERPRINTS[(0, 0)], 200000, expected=named)
        raise AssertionError("the start from the named step must read the named documents")
    except RuntimeError:
        pass
    os.environ["ZONKEY_EXPECT_FIRST_BATCH"] = named                               # read from the environment
    try:
        assert check_expected_first_batch(first, 200000) is None
    finally:
        del os.environ["ZONKEY_EXPECT_FIRST_BATCH"]
    print("launch check: a bare fingerprint at every start, step:fingerprint only at the start from that step")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
