"""The restored document order, end to end through Lightning (CPU, a toy module, no dataset).

A run is interrupted in the middle of an epoch and restored from a checkpoint written at the end
of a batch, as the real run's are. The documents of every later step must be the ones the
uninterrupted run reads, the restored epoch must end after the steps it still owed, and a second
interruption must not skip anything twice. One rank of a two-rank order is enough: the trainer
never looks at the other one.

Run: python tests/test_data_resume_lightning.py   (or with pytest)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from data.wiki_chars import ShardedShuffleSampler, resume_data_position

N, WORLD, BATCH, SEED = 205, 2, 4, 77          # 25 steps per epoch, 5 documents never read
PER_EPOCH = N // (WORLD * BATCH)


class _Ids(torch.utils.data.Dataset):
    def __len__(self):
        return N

    def __getitem__(self, i):
        return torch.tensor(i)


class _Toy(pl.LightningModule):
    """Manual optimization and one optimizer step per batch, like PlZonkey."""

    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.w = torch.nn.Parameter(torch.zeros(()))
        self.seen = {}
        self.sampler = None

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        self.manual_backward(self.w * batch.float().mean())
        opt.step()
        opt.zero_grad()
        self.seen[int(self.trainer.global_step)] = (int(self.trainer.current_epoch), batch.tolist())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.0)

    def on_save_checkpoint(self, checkpoint):
        progress = self.trainer.fit_loop.epoch_loop.batch_progress.current
        checkpoint["data_state"] = self.sampler.state(self.trainer.current_epoch, progress.processed)


def _run(max_steps, directory, ckpt=None, every=None, use_recorded_seed=True):
    model = _Toy()
    seed, start_epoch, start_batch = SEED, 0, 0
    if ckpt is not None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        seed, start_epoch, start_batch, _ = resume_data_position(
            state, N, WORLD * BATCH, None if use_recorded_seed else SEED)
    sampler = ShardedShuffleSampler(N, WORLD, 0, BATCH, seed, start_epoch=start_epoch, start_batch=start_batch)
    model.sampler = sampler
    loader = torch.utils.data.DataLoader(_Ids(), batch_size=BATCH, sampler=sampler, drop_last=True, num_workers=0)
    callbacks = []
    if every:
        callbacks.append(ModelCheckpoint(dirpath=directory, filename="{step}", every_n_train_steps=every, save_top_k=-1))
    trainer = pl.Trainer(max_steps=max_steps, max_epochs=-1, accelerator="cpu", devices=1, logger=False,
                         enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=bool(every),
                         callbacks=callbacks, use_distributed_sampler=False, num_sanity_val_steps=0)
    trainer.fit(model, loader, ckpt_path=ckpt)
    return model.seen


def test_restored_run_reads_what_the_uninterrupted_run_reads():
    with tempfile.TemporaryDirectory() as tmp:
        whole = _run(70, tmp)                                   # 2.8 epochs without interruption
        assert sorted(whole) == list(range(1, 71))
        assert [whole[s][0] for s in (25, 26, 50, 51)] == [0, 1, 1, 2]
        first = _run(37, tmp, every=6)                          # interrupted in epoch 1; checkpoints at 6, 12, ..., 36
        assert all(first[s] == whole[s] for s in first)
        ckpt = os.path.join(tmp, "step=36.ckpt")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        current = state["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"]
        assert state["epoch"] == 1 and current["processed"] == 11 and state["data_state"]["consumed_batches"] == 11
        assert state["data_state"]["seed"] == SEED
        # restored: steps 37.. are the uninterrupted run's, epoch 1 ends after the 14 steps it owed
        second = _run(58, tmp, ckpt=ckpt, every=6)              # checkpoints at 42, 48, 54 on top
        assert sorted(second) == list(range(37, 59))
        for s in second:
            assert second[s] == whole[s], (s, second[s], whole[s])
        assert second[50][0] == 1 and second[51][0] == 2
        # the same from the environment's seed when the checkpoint is an old one without the record
        old = dict(state)
        old.pop("data_state")
        old_path = os.path.join(tmp, "old.ckpt")
        torch.save(old, old_path)
        again = _run(45, tmp, ckpt=old_path, use_recorded_seed=False)
        assert all(again[s] == whole[s] for s in again) and sorted(again) == list(range(37, 46))
        # a second interruption, now in epoch 2: nothing skipped twice
        third = _run(70, tmp, ckpt=os.path.join(tmp, "step=54.ckpt"))
        assert sorted(third) == list(range(55, 71))
        assert all(third[s] == whole[s] for s in third)
    print("Lightning " + pl.__version__ + ": restored runs read the uninterrupted run's documents, twice in a row")


if __name__ == "__main__":
    test_restored_run_reads_what_the_uninterrupted_run_reads()
    print("ALL TESTS PASSED")
