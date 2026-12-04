# Import from the external HuggingFace datasets library
import os
import sys
import unicodedata
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets import load_dataset
from configs.default_config import Config
from utils.content_id import prefix_hash  # rolling hash for the windows' content ids

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


# 0 = PAD, 1 = END (appended after the text).
# In "latin1" mode (default for backward compatibility with existing checkpoints/configs), 2 = UNK.
# In "utf8" mode (selected via Config.TEXT_ENCODING = "utf8"), every text byte in valid UTF-8 lies in
# [2, 244] (Unicode ends at U+10FFFF, lead byte 0xF4 = 244; control bytes 0 and 1 are stripped), so
# TOKENIZER_VOCAB_SIZE_CHARS = 256 holds lossless raw UTF-8 for any language while ASCII 32..126 keeps
# the exact same integer IDs as Latin-1.
UNK_ID = 2
_FIXES = {"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"',
          "–": "-", "—": "-", "―": "-", "−": "-", "‐": "-", "‑": "-", "…": "...",
          "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "œ": "oe", "Œ": "OE"}


def encode_utf8_bytes(text: str) -> bytes:
    """Lossless UTF-8 bytes with only reserved token IDs 0 (PAD) and 1 (END) removed."""
    raw = text.encode("utf-8")
    if b"\x00" in raw or b"\x01" in raw:
        raw = raw.translate(None, b"\x00\x01")
    return raw


def _text_to_ids_latin1(text: str) -> list[int]:
    """Legacy Latin-1 text -> id mapping (accent stripping + _FIXES + UNK_ID=2)."""
    ids = []
    for ch in text:
        ch = _FIXES.get(ch, ch)
        if len(ch) == 1 and 2 <= ord(ch) < 256:
            ids.append(ord(ch))
            continue
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        if not base:
            continue                            # bare combining mark (stress accents): drop
        if all(2 <= ord(c) < 256 for c in base):
            ids.extend(ord(c) for c in base)
        elif not ids or ids[-1] != UNK_ID:
            ids.append(UNK_ID)
    return ids


def text_to_ids(text: str, encoding: str | None = None) -> list[int]:
    """Text -> token IDs in [2, 255] (never emits 0=PAD or 1=END).
    Defaults to Config.TEXT_ENCODING ('latin1' default, or 'utf8' raw bytes)."""
    mode = (encoding or getattr(Config, "TEXT_ENCODING", "latin1")).lower()
    if mode == "latin1":
        return _text_to_ids_latin1(text)
    return list(encode_utf8_bytes(text))


def ids_to_text(token_ids, encoding: str | None = None) -> str:
    """Token IDs -> text. Drops 0 (PAD) and 1 (END).
    In 'utf8' mode, decodes raw UTF-8 bytes (replacing any malformed byte with U+FFFD).
    In 'latin1' mode, maps id i -> chr(i) with 2 -> U+FFFD."""
    values = token_ids.detach().reshape(-1).tolist() if torch.is_tensor(token_ids) else list(token_ids)
    mode = (encoding or getattr(Config, "TEXT_ENCODING", "latin1")).lower()
    if mode == "latin1":
        return "".join(chr(0xFFFD) if int(x) == 2 else chr(int(x) % 256) for x in values if int(x) not in (0, 1))
    return bytes(int(x) % 256 for x in values if int(x) >= 2).decode("utf-8", errors="replace")


def utf8_valid_byte_rate(token_ids) -> float:
    """Share of non-PAD/non-END byte IDs that belong to valid UTF-8 code points."""
    values = token_ids.detach().reshape(-1).tolist() if torch.is_tensor(token_ids) else list(token_ids)
    raw = bytes(int(x) % 256 for x in values if int(x) >= 2)
    if not raw:
        return 1.0
    bad = 0
    pos = 0
    n = len(raw)
    while pos < n:
        try:
            raw[pos:].decode("utf-8", errors="strict")
            break
        except UnicodeDecodeError as err:
            bad += max(1, err.end - err.start)
            pos += max(1, err.end)
    return (n - bad) / n


def load_wikipedia_split(split: str, wiki_lang: str | None = None):
    """Load a wikimedia/wikipedia split offline first, falling back to online download once if uncached."""
    lang = str(wiki_lang or getattr(Config, "WIKI_LANG", "20231101.en"))
    try:
        return load_dataset("wikimedia/wikipedia", lang, split=split)
    except Exception:
        # First run for a newly selected language (e.g. 20231101.ja) when offline flags were set at startup:
        # allow HuggingFace datasets/hub to fetch and cache once, then restore offline flags.
        import datasets.config
        import huggingface_hub.constants
        prev_ds = datasets.config.HF_DATASETS_OFFLINE
        prev_hub = huggingface_hub.constants.HF_HUB_OFFLINE
        prev_env = os.environ.get("HF_DATASETS_OFFLINE")
        try:
            datasets.config.HF_DATASETS_OFFLINE = False
            huggingface_hub.constants.HF_HUB_OFFLINE = False
            os.environ["HF_DATASETS_OFFLINE"] = "0"
            print(f"Caching wikimedia/wikipedia ({lang}, split={split})...", flush=True)
            return load_dataset("wikimedia/wikipedia", lang, split=split)
        finally:
            datasets.config.HF_DATASETS_OFFLINE = prev_ds
            huggingface_hub.constants.HF_HUB_OFFLINE = prev_hub
            if prev_env is not None:
                os.environ["HF_DATASETS_OFFLINE"] = prev_env


def load_wikipedia(max_examples: int | None = None):
    split = "train[:95%]" if max_examples is None else f"train[:{max_examples}]"
    return load_wikipedia_split(split)


def collate_char(batch):
    return {
        "full_texts": torch.stack([item["tokens"] for item in batch], dim=0),
        "prefix_hash": torch.stack([item["prefix_hash"] for item in batch], dim=0),
    }


def _pad_or_cut(tokens: list[int], n: int) -> list[int]:
    if len(tokens) == n - 1:
        tokens.append(1)
    elif len(tokens) < n:
        tokens.extend([1] + [0] * (n - len(tokens) - 1))
    elif len(tokens) > n:
        tokens = tokens[:n]
    return tokens


class WikipediaCharsDataset(Dataset):
    def __init__(
        self,
        max_examples: int | None = None,
        max_doc_length: int | None = None,
        encoding: str | None = None,
        chunk_long_docs: bool | None = None,
        chunk_min_bytes: int | None = None,
    ):
        self.wiki_dataset = load_wikipedia(max_examples=max_examples)
        # Read HERE, in the process that builds the loader, and carried to the workers with the
        # dataset. A worker started by forkserver or spawn (the default from Python 3.14) imports
        # the default Config: scripts/train.py applies the parameter file only in the main
        # process. Reading Config in __getitem__ cut every document at the default 1,024
        # characters whatever the run configured (found 2026-11-27).
        self.max_doc_length = int(max_doc_length or Config.MAX_DOC_LENGTHS[0])
        self.encoding = str(encoding or getattr(Config, "TEXT_ENCODING", "latin1")).lower()
        self.chunk_long_docs = bool(
            getattr(Config, "CHUNK_LONG_DOCS", False) if chunk_long_docs is None else chunk_long_docs
        )
        self.chunk_min_bytes = int(
            getattr(Config, "CHUNK_MIN_BYTES", 128) if chunk_min_bytes is None else chunk_min_bytes
        )
        self.cum_chunks = None
        if self.chunk_long_docs:
            self.cum_chunks = self._build_chunk_index()

    def _build_chunk_index(self) -> torch.Tensor:
        n = self.max_doc_length
        min_b = max(1, min(self.chunk_min_bytes, n))
        ds = self.wiki_dataset
        if self.encoding != "latin1" and hasattr(ds, "data") and "text" in getattr(ds.data, "column_names", ()):
            import pyarrow.compute as pc
            lens = pc.binary_length(ds.data.column("text")).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        else:
            lens = np.fromiter(
                (
                    len(encode_utf8_bytes(row["text"]))
                    if self.encoding != "latin1"
                    else len(_text_to_ids_latin1(row["text"]))
                    for row in ds
                ),
                dtype=np.int64,
                count=len(ds),
            )
        counts = (lens // n) + ((lens % n) >= min_b).astype(np.int64)
        cum = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(counts, out=cum[1:])
        return torch.from_numpy(cum).share_memory_()

    def __len__(self):
        if self.cum_chunks is not None:
            return int(self.cum_chunks[-1].item())
        return len(self.wiki_dataset)

    def __getitem__(self, idx: int):
        n = self.max_doc_length
        if self.cum_chunks is not None:
            doc_idx = int(torch.searchsorted(self.cum_chunks, int(idx), right=True).item()) - 1
            chunk_idx = int(idx) - int(self.cum_chunks[doc_idx].item())
            text = self.wiki_dataset[doc_idx]["text"]
            start = chunk_idx * n
            end = start + n
            if self.encoding != "latin1":
                raw = encode_utf8_bytes(text)
                seg = raw[start:end]
                if not seg and raw:
                    seg = raw[-n:]
                tokens = list(seg)
            else:
                all_tokens = _text_to_ids_latin1(text)
                seg = all_tokens[start:end]
                if not seg and all_tokens:
                    seg = all_tokens[-n:]
                tokens = seg
        else:
            text = self.wiki_dataset[idx]["text"]
            if self.encoding != "latin1":
                tokens = list(encode_utf8_bytes(text)[: n + 1])
            else:
                tokens = _text_to_ids_latin1(text)

        tokens = _pad_or_cut(tokens, n)
        return {
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "prefix_hash": torch.tensor(prefix_hash(tokens), dtype=torch.long),
        }


class ShardedShuffleSampler(torch.utils.data.Sampler):
    """Several GPUs (Config.NUM_GPUS): every rank builds the SAME shuffled order of all documents
    (from the seed and the epoch) and takes every world_size-th one, so the documents of a step
    are disjoint between the GPUs and an epoch reads the data once. The order is cut to a whole
    number of batches per rank: the ranks meet in every step to average their gradients, so they
    must take the same number of steps. The seed is drawn once per start of a run (run_trainer),
    so a resumed run does not replay the order it was interrupted in."""

    def __init__(self, num_documents: int, world_size: int, rank: int, batch_size: int, seed: int):
        assert 0 <= rank < world_size
        self.num_documents, self.world_size, self.rank, self.seed = int(num_documents), int(world_size), int(rank), int(seed)
        self.per_rank = (self.num_documents // (self.world_size * int(batch_size))) * int(batch_size)
        assert self.per_rank > 0, "fewer documents than one batch per rank"
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:       # Lightning calls this at the start of every epoch
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.per_rank

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.num_documents, generator=generator)
        return iter(order[: self.per_rank * self.world_size][self.rank :: self.world_size].tolist())


def create_dataloader(
    batch_size: int = 3,
    max_examples: int | None = None,
    num_workers: int = 0,
    shuffle: bool = True,
    max_doc_length: int | None = None,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
) -> torch.utils.data.DataLoader:
    dataset = WikipediaCharsDataset(max_examples=max_examples, max_doc_length=max_doc_length)
    unit = "UTF-8 bytes" if dataset.encoding != "latin1" else "characters"
    mode_desc = (
        f"contiguous {dataset.max_doc_length}-byte blocks (min {dataset.chunk_min_bytes}B, {len(dataset):,} blocks)"
        if dataset.chunk_long_docs
        else f"documents cut at {dataset.max_doc_length} {unit} ({len(dataset):,} articles)"
    )
    print(
        f"Data ({getattr(Config, 'WIKI_LANG', '20231101.en')}): {mode_desc}, {batch_size} per batch, {num_workers} workers"
        + (f", rank {rank} of {world_size} (a step holds {world_size * batch_size} items)" if world_size > 1 else "")
    )

    collate_fn = partial(collate_char)
    sampler = None
    if world_size > 1:
        sampler = ShardedShuffleSampler(len(dataset), world_size, rank, batch_size, seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        # A training pass ends in a whole batch: one GPU used to end each pass with the remainder
        # (6,087,423 articles in batches of 30: a batch of 3, a full optimizer step on 3 documents).
        # In the paper's run (batches of 38, a last batch of 13) the boundary rates moved right after
        # that step (paper_v2 RESULTS.md, H1c; cause not established). Loaders that keep the order
        # (shuffle False) still read every document.
        drop_last=sampler is not None or bool(shuffle),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=True,
        collate_fn=collate_fn,
        prefetch_factor=4 if num_workers > 0 else None,
    )
