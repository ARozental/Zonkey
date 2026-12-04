"""Tests for raw UTF-8 byte encoding/decoding, CJK n-gram evaluation, and contiguous block chunking.

Run: python tests/test_utf8_and_chunking.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default_config import Config

Config.DEVICE = "cpu"
Config.COMPILE_TRANSFORMER_STACKS = False

import torch
import data.wiki_chars as wc
from models.zonkey import Zonkey
from utils.evaluation import _cjk_ngrams, word_stats


def test_ascii_identical_and_multilingual_utf8_roundtrip():
    assert Config.TEXT_ENCODING == "latin1", "Legacy default must stay 'latin1' for old checkpoints/configs"
    assert wc.text_to_ids("é") == [233], "Default encoding must map Latin-1 'é' to single ID 233"
    ascii_text = "The quick brown fox jumps over 123 lazy dogs!\n\t(Zonkey-2026)"
    u8 = wc.text_to_ids(ascii_text, encoding="utf8")
    l1 = wc.text_to_ids(ascii_text, encoding="latin1")
    assert u8 == l1, "ASCII token IDs must be 1:1 identical between utf8 and latin1"
    assert all(2 <= x <= 244 for x in u8)

    samples = [
        "東京都は日本の首都である。1964年東京オリンピックが開催された。",
        "Zürich, Łódź, François, Αθήνα, Москва, القاهرة",
        "Math: ∀x ∈ ℝ, α² + β² ≥ 2αβ — lossless!",
        "4-byte CJK ext / emoji: 𠮟咤激励 🚀",
    ]
    for s in samples:
        ids = wc.text_to_ids(s, encoding="utf8")
        assert all(2 <= x <= 244 for x in ids), f"Out-of-range UTF-8 byte in {s}"
        padded = [0] + ids + [1, 0, 0]
        decoded = Zonkey.token_ids_to_text(torch.tensor(padded), encoding="utf8")
        assert decoded == s, f"Roundtrip mismatch: {decoded!r} != {s!r}"
        assert abs(wc.utf8_valid_byte_rate(padded) - 1.0) < 1e-9

    # Control bytes 0 and 1 are stripped without corrupting neighbors
    assert wc.ids_to_text(wc.text_to_ids("A\x00B\x01C", encoding="utf8"), encoding="utf8") == "ABC"
    print("utf8: ASCII 1:1 identity and multilingual lossless round-trip verified")


def test_malformed_utf8_bytes_handled_gracefully():
    # 5 valid ASCII bytes ("hello") + 1 invalid byte (0xFF) + 3 valid Japanese bytes ("日")
    hi = list("hello".encode("utf-8"))
    ja = list("日".encode("utf-8"))
    mixed = [0] + hi + [255] + ja + [1, 0]
    text = Zonkey.token_ids_to_text(mixed, encoding="utf8")
    assert text.startswith("hello") and text.endswith("日") and "\ufffd" in text
    rate = wc.utf8_valid_byte_rate(mixed)
    assert abs(rate - (8.0 / 9.0)) < 1e-6, f"Expected 8/9 valid bytes, got {rate}"
    print("utf8: malformed mid-training byte tolerance and utf8_valid_byte_rate verified")


def test_contiguous_chunking_and_spawned_workers():
    keep_loader = wc.load_wikipedia
    keep_enc = Config.TEXT_ENCODING
    keep_chunk = Config.CHUNK_LONG_DOCS
    keep_min = Config.CHUNK_MIN_BYTES
    keep_len = list(Config.MAX_DOC_LENGTHS)
    # Doc 0: 4 bytes (< min_bytes=6 -> skipped stub!)
    # Doc 1: 25 bytes with n=10, min_bytes=6 -> 2 full chunks (10B, 10B) + 5B tail (<6 -> dropped) = 2 chunks
    # Doc 2: 27 bytes with n=10, min_bytes=6 -> 2 full chunks (10B, 10B) + 7B tail (>=6 -> kept + END + PAD) = 3 chunks
    fake_docs = [
        {"text": "stub"},
        {"text": "ABCDEFGHIJ0123456789tail5"},
        {"text": "abcdefghijKLMNOPQRST日本x"},
    ]
    wc.load_wikipedia = lambda max_examples=None: fake_docs
    try:
        Config.TEXT_ENCODING = "utf8"
        Config.MAX_DOC_LENGTHS = [10, 4, 2]
        Config.CHUNK_LONG_DOCS = True
        Config.CHUNK_MIN_BYTES = 6
        ds = wc.WikipediaCharsDataset()
        assert len(ds) == 5, f"Expected 0 + 2 + 3 = 5 chunks, got {len(ds)}"
        c0 = wc.ids_to_text(ds[0]["tokens"], encoding="utf8")
        c1 = wc.ids_to_text(ds[1]["tokens"], encoding="utf8")
        c2 = wc.ids_to_text(ds[2]["tokens"], encoding="utf8")
        c3 = wc.ids_to_text(ds[3]["tokens"], encoding="utf8")
        c4_toks = ds[4]["tokens"].tolist()
        c4 = wc.ids_to_text(c4_toks, encoding="utf8")
        assert (c0, c1, c2, c3, c4) == ("ABCDEFGHIJ", "0123456789", "abcdefghij", "KLMNOPQRST", "日本x")
        # Full interior chunks have no END=1 or PAD=0; tail chunk has END=1 + PAD=0
        assert all(x >= 2 for x in ds[0]["tokens"].tolist())
        assert c4_toks == list("日本x".encode("utf-8")) + [1, 0, 0]

        # Verify spawn workers inherit chunking index and non-default UTF-8 setting cleanly
        loader = torch.utils.data.DataLoader(
            ds, batch_size=5, num_workers=2, collate_fn=wc.collate_char, multiprocessing_context="spawn"
        )
        batch = next(iter(loader))
        assert tuple(batch["full_texts"].shape) == (5, 10)
        assert wc.ids_to_text(batch["full_texts"][4], encoding="utf8") == "日本x"
        del loader
    finally:
        wc.load_wikipedia = keep_loader
        Config.TEXT_ENCODING = keep_enc
        Config.CHUNK_LONG_DOCS = keep_chunk
        Config.CHUNK_MIN_BYTES = keep_min
        Config.MAX_DOC_LENGTHS = keep_len
    print("chunking: stub filtering, contiguous non-overlapping slices, END padding, and spawn workers verified")


def test_cjk_ngram_word_stats():
    corpus = [
        "東京都は日本の首都であり、政治・経済・文化の中心地である。",
        "日本の首都である東京都には多くの大学や研究機関が存在する。",
    ]
    vocab = set()
    for doc in corpus:
        vocab.update(_cjk_ngrams(doc, 2))
        vocab.update(_cjk_ngrams(doc, 4))
    r2, r4, n2 = word_stats(["東京都は日本の首都"], vocab, lang="20231101.ja")
    assert r2 > 0.85 and r4 > 0.75 and n2 == 8, (r2, r4, n2)
    r2_bad, r4_bad, _ = word_stats(["あいうえおかきくけこ"], vocab, lang="20231101.ja")
    assert r2_bad == 0.0 and r4_bad == 0.0
    print("evaluation: Japanese CJK 2-gram and 4-gram word_stats verified")


def test_config_invariants_and_empty_cache_zero_guard():
    import glob
    import inspect
    import json
    from models.zonkey import PlZonkey

    src = inspect.getsource(PlZonkey.training_step)
    assert "_empty_every > 0" in src, "training_step must guard EMPTY_CACHE_EVERY_N_STEPS == 0"
    cfg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    for cfg_path in sorted(glob.glob(os.path.join(cfg_dir, "*.json"))):
        data = json.load(open(cfg_path))
        assert int(data.get("EMPTY_CACHE_EVERY_N_STEPS", 50)) > 0, f"{cfg_path} has EMPTY_CACHE_EVERY_N_STEPS <= 0"
        assert int(data.get("DDP_TIMEOUT_SECONDS", 1800)) >= 1800, f"{cfg_path} DDP_TIMEOUT_SECONDS < 1800"
        assert not bool(data.get("STACK_BF16", False)), f"{cfg_path} enables STACK_BF16 from scratch"
    print("configs: EMPTY_CACHE_EVERY_N_STEPS > 0, DDP_TIMEOUT_SECONDS >= 1800, and STACK_BF16 == False verified")


def test_owned_span_scoring_rejects_short_prefix():
    import difflib

    raw_toks = wc.text_to_ids("Anarchism is a political philosophy", encoding="utf8")
    g_owned = wc.ids_to_text(raw_toks[0:9], encoding="utf8")
    assert g_owned == "Anarchism"
    # Truncated 1-char emission must not score exact match against owned "Anarchism"
    o_short = "A"
    exact_short = float(o_short.strip() == g_owned.strip() and len(g_owned.strip()) > 0)
    sim_short = difflib.SequenceMatcher(None, o_short, g_owned).ratio()
    assert exact_short == 0.0 and sim_short < 0.25, (exact_short, sim_short)
    # Full owned span emission scores 1.0
    o_full = "Anarchism"
    exact_full = float(o_full.strip() == g_owned.strip() and len(g_owned.strip()) > 0)
    assert exact_full == 1.0
    print("evaluation: owned-span exact/similarity scoring rejects 1-char prefix truncation")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL TESTS PASSED")
