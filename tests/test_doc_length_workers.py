"""The loader's worker processes must cut documents at the configured length, and the existence
minimum is its own setting.

Until 2026-11-27 the dataset read Config.MAX_DOC_LENGTHS[0] inside __getitem__. A worker started by
spawn or forkserver (the default from Python 3.14) imports the default Config, because the
parameter file is applied only in the main process, so every batch was 1,024 characters wide
whatever the run configured.

Run: python tests/test_doc_length_workers.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default_config import Config

Config.DEVICE = "cpu"
Config.COMPILE_TRANSFORMER_STACKS = False

import torch


def _fake_wikipedia(max_examples=None):
    return [{"text": ("word%d " % i) * 400} for i in range(16)]      # every article longer than any length used here


def test_workers_cut_at_the_configured_length():
    import data.wiki_chars as wc
    keep_loader, keep_len = wc.load_wikipedia, list(Config.MAX_DOC_LENGTHS)
    wc.load_wikipedia = _fake_wikipedia
    default = keep_len[0]
    try:
        for length in (300, default + 77):
            Config.MAX_DOC_LENGTHS = [length] + keep_len[1:]            # what a parameter file does, main process only
            dataset = wc.WikipediaCharsDataset()
            assert dataset.max_doc_length == length
            loader = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=2, collate_fn=wc.collate_char,
                                                 multiprocessing_context="spawn")
            batch = next(iter(loader))
            assert tuple(batch["full_texts"].shape) == (4, length), batch["full_texts"].shape
            assert int((batch["full_texts"][:, -1] > 1).sum()) == 4      # cut, not padded
            del loader
        short = wc.WikipediaCharsDataset(max_doc_length=40)             # explicit length wins over Config
        assert short[0]["tokens"].shape[0] == 40
    finally:
        wc.load_wikipedia, Config.MAX_DOC_LENGTHS = keep_loader, keep_len
    print("loader: spawned workers cut documents at the configured length (300 and %d), not at the default" % (default + 77))


def test_padding_and_end_token_unchanged():
    import data.wiki_chars as wc
    keep_loader = wc.load_wikipedia
    wc.load_wikipedia = lambda max_examples=None: [{"text": "abc"}, {"text": "x" * 9}, {"text": "y" * 10}, {"text": "z" * 30}]
    try:
        ds = wc.WikipediaCharsDataset(max_doc_length=10)
        assert ds[0]["tokens"].tolist() == [97, 98, 99, 1, 0, 0, 0, 0, 0, 0]      # text, END, padding
        assert ds[1]["tokens"].tolist() == [120] * 9 + [1]                        # one short: END fits
        assert ds[2]["tokens"].tolist() == [121] * 10                             # exactly full: no END
        assert ds[3]["tokens"].tolist() == [122] * 10                             # cut
    finally:
        wc.load_wikipedia = keep_loader
    print("loader: padding, END token and cut are as before")


def test_existence_minimum_is_its_own_setting():
    from models.zonkey_layer import ZonkeyLayer
    probs = torch.tensor([[0.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    keep = getattr(Config, "EXISTENCE_MIN", None)
    try:
        Config.EXISTENCE_MIN = None
        old = ZonkeyLayer.bos_probs_to_inferred_real_position(None, probs)
        assert abs(float(old.min()) - Config.EPS) < 1e-9 and Config.EPS == 1e-7
        Config.EXISTENCE_MIN = 1e-6
        new = ZonkeyLayer.bos_probs_to_inferred_real_position(None, probs)
        assert abs(float(new.min()) - 1e-6) < 1e-9
        assert torch.equal(new[:, :2], old[:, :2])                                 # inside the unit nothing changes
        assert Config.EPS == 1e-7                                                  # the optimizers' epsilon is untouched
    finally:
        Config.EXISTENCE_MIN = keep
    print("existence: EXISTENCE_MIN sets the smallest existence (1e-6), Config.EPS stays 1e-7")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
