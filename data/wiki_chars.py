# Import from the external HuggingFace datasets library
import torch
import sys
import os
import unicodedata

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets import load_dataset
from torch.utils.data import Dataset
from configs.default_config import Config
from utils.content_id import prefix_hash  # rolling hash for the windows' content ids
from functools import partial
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'


# 0 = PAD, 1 = END (appended after the text), 2 = "foreign character".
UNK_ID = 2
_FIXES = {"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"',
          "–": "-", "—": "-", "―": "-", "−": "-", "‐": "-", "‑": "-", "…": "...",
          "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "œ": "oe", "Œ": "OE"}


def text_to_ids(text: str) -> list[int]:
    """The only text -> id mapping. Keeps Latin-1 as is, strips accents outside it
    (š->s, ā->a, ō->o), maps typographic punctuation to ASCII, emits one UNK per run of
    anything else, and never emits 0 (PAD) or 1 (END). Every id is in [2, 255], so the
    256-entry embedding and the chr(i % 256) decode are unchanged."""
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


def load_wikipedia(max_examples: int | None = None):
    if max_examples is None:
        split = "train[:95%]"
    else:
        split = f"train[:{max_examples}]"
    wiki_dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split=split)
    return wiki_dataset


def collate_char(batch):
    return {
        "full_texts": torch.stack([item["tokens"] for item in batch], dim=0),
        "prefix_hash": torch.stack([item["prefix_hash"] for item in batch], dim=0),
    }


class WikipediaCharsDataset(Dataset):
    def __init__(self, max_examples: int | None = None, max_doc_length: int | None = None):
        self.wiki_dataset = load_wikipedia(max_examples=max_examples)
        # Read HERE, in the process that builds the loader, and carried to the workers with the
        # dataset. A worker started by forkserver or spawn (the default from Python 3.14) imports
        # the default Config: scripts/train.py applies the parameter file only in the main
        # process. Reading Config in __getitem__ cut every document at the default 1,024
        # characters whatever the run configured (found 2026-11-27).
        self.max_doc_length = int(max_doc_length or Config.MAX_DOC_LENGTHS[0])

    def __len__(self):
        return len(self.wiki_dataset)

    def __getitem__(self, idx: int):
        article = self.wiki_dataset[idx]
        text = article["text"]

        tokens = text_to_ids(text)

        n = self.max_doc_length
        if len(tokens) == n - 1:
            tokens.append(1)
        elif len(tokens) < n:
            padding = [1] + [0] * (n - len(tokens) - 1)
            tokens.extend(padding)
        elif len(tokens) > n:
            tokens = tokens[:n]

        return {"tokens": torch.tensor(tokens, dtype=torch.long),
                "prefix_hash": torch.tensor(prefix_hash(tokens), dtype=torch.long)}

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
    print(f"Data: documents are cut at {dataset.max_doc_length} characters, {batch_size} per batch, {num_workers} workers"
          + (f", rank {rank} of {world_size} (a step holds {world_size * batch_size} documents)" if world_size > 1 else ""))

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
