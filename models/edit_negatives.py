"""Local, one-item alternatives for the parent reconstruction loss.

Sample uniformly among whole owned items with a majority Splitter share.
The original compressor existence probabilities stay fixed during re-encoding.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from configs.default_config import Config


@dataclass(frozen=True)
class _Source:
    # Detached inputs for this forward only. A parent can request an edit of a
    # particular child even when it wasn't sampled for that child's own bank.
    windows: torch.Tensor
    existence: torch.Tensor
    weights: torch.Tensor
    ids: torch.Tensor
    byte_groups: torch.Tensor | None
    child_rows: torch.Tensor | None
    row_at: torch.Tensor
    lower: "_Source | None"


@dataclass(frozen=True)
class EditBank:
    codes: torch.Tensor  # [document, packed position, candidate, dimension]
    valid: torch.Tensor  # [document, packed position, candidate]
    source: _Source


def _byte_groups(ids: torch.Tensor) -> torch.Tensor:
    """Interchangeable bytes that preserve UTF-8 validity even at a window edge.

    Split continuation bytes at the restrictions for E0, ED, F0 and F4. Those
    four special lead bytes have no interchangeable lead in their class.
    """
    if getattr(Config, "TEXT_ENCODING", "latin1").lower() == "latin1":
        # data.wiki_chars reserves 2 for unknown characters only in Latin-1.
        return torch.where(ids > 2, 0, -1)
    group = torch.full_like(ids, -1)
    for index, (lo, hi) in enumerate(((2, 127), (128, 143), (144, 159), (160, 191),
                                      (194, 223), (225, 239), (241, 243))):
        group = torch.where((ids >= lo) & (ids <= hi), index, group)
    return group.masked_fill(ids == 237, -1)  # ED


def _draw(weights: torch.Tensor, count: int, *, distinct: bool):
    """Uniform positions within a unit. Mask unavailable draws without resampling."""
    if distinct:
        # Two byte edits must change *different* positions. When a source is
        # shorter than count, keep the tensor shape and mask the excess.
        if count > weights.shape[-1]:
            weights = F.pad(weights, (0, count - weights.shape[-1]))
        scores = torch.rand_like(weights).masked_fill_(weights == 0, -1)
        score, pos = scores.topk(count)
    else:
        # A recursive edit and a whole-child replacement may use the same
        # child. This is essential for windows with only one child.
        weights = weights[:, None, :].expand(-1, count, -1)
        scores = torch.rand_like(weights).masked_fill_(weights == 0, -1)
        score, pos = scores.max(dim=-1)
    return pos.masked_fill(score < 0, 0), score >= 0


def _donors(source: _Source, row: torch.Tensor, slots: torch.Tensor):
    """Pick a different real in-batch item. A failed draw never becomes a negative."""
    # A fixed number of choices keeps the compressor batch shape constant and
    # avoids building a [number of edits, number of input items] matrix.
    ids = source.ids[row, slots]
    mass = source.weights.flatten()
    probs = mass + (mass.sum() == 0).to(mass.dtype)
    choices = torch.multinomial(probs, ids.numel() * 16, replacement=True).reshape(-1, 16)
    other = source.ids.flatten()[choices]
    ok = (mass[choices] > 0) & (other != ids[:, None])
    if source.byte_groups is not None:
        groups = source.byte_groups
        ok &= groups.flatten()[choices] == groups[row, slots, None]
    first = ok.int().argmax(dim=-1, keepdim=True)
    idx = choices.gather(1, first).squeeze(1)
    return idx, ok.any(dim=-1)


def _encode_edits(layer, source: _Source, rows: torch.Tensor, count: int,
                  fine_depth: int | None = None, fine: torch.Tensor | None = None):
    """Change one complete child per candidate, recursively down to one byte.

    fine_depth: how many levels a fine edit may descend. None: down to one byte (the
    negatives' rule). 1: one item inside the drawn child changes and nothing below it (the
    auxiliary decoder rows' rule, local_edit_codes). 0: whole items only.
    fine: [n, count] bool, the candidates that are fine edits. None: the first half of every
    row's candidates."""
    n = rows.numel()
    slots, valid = _draw(source.weights[rows], count, distinct=layer.level == 0)
    slots = slots.reshape(-1)
    valid = valid.reshape(-1)
    row = rows[:, None].expand(-1, count).reshape(-1)
    items = layer.as_children(source.windows)
    original = items[row, slots]
    donor_idx, donor_ok = _donors(source, row, slots)
    replacement = items.flatten(0, 1)[donor_idx]

    if source.lower is not None and (fine_depth is None or fine_depth > 0):
        # Half of the alternatives change an item *inside* this specific child.
        # Descend by source occurrence, never by nearest code or text hash.
        if fine is None:
            num_fine = (count + 1) // 2
            fine = torch.arange(n * count, device=rows.device).view(n, count)[:, :num_fine].reshape(-1)
        else:
            fine = fine.reshape(-1).nonzero(as_tuple=True)[0]
        if fine.numel():
            child = source.child_rows[row[fine], slots[fine]]
            edits, usable = _encode_edits(layer.previous_layer, source.lower, child.clamp_min(0), 1,
                                          fine_depth=None if fine_depth is None else fine_depth - 1)
            usable = usable.view(-1) & (child >= 0)
            norm = original[fine].norm(dim=-1, keepdim=True)
            edited = F.normalize(edits[:, 0], dim=-1) * norm
            replacement[fine] = edited.to(replacement.dtype)
            # Don't silently count a whole-item fallback as a fine edit.
            donor_ok[fine] = usable

    valid &= donor_ok & (replacement != original).any(dim=-1)
    mutated = items[row]  # advanced indexing makes a copy, preserving the original
    mutated[torch.arange(row.numel(), device=row.device), slots] = replacement
    tokens = mutated.reshape(row.numel(), -1, source.windows.shape[-1])
    compressed = layer.compress(layer.norm_tokens(tokens), source.existence[row])
    codes = F.normalize(compressed.flatten(1).float(), dim=-1).reshape(n, count, -1)
    valid = valid.view(n, count) & (codes.norm(dim=-1) > 0)
    if count > 1:
        # Do not count coincident alternatives twice, even after compression.
        dup = (codes[:, :, None] == codes[:, None, :]).all(dim=-1)
        valid &= ~(dup.tril(-1) & valid[:, None, :]).any(dim=-1)
    return codes.masked_fill(~valid[..., None], 0), valid


@torch.no_grad()
def build_edit_source(
    layer, all_sentence_vectors, is_real_inferred, all_p_exist_share,
    all_bos_starts, all_owned_end, all_tokens, child_ids, original_position,
    num_sentences_per_doc, lower_source: "_Source | None" = None,
) -> "_Source | None":
    """This forward's windows of one level as a place to make local edits: which items a
    window owns (a whole item, a majority Splitter share), what they are, and for levels >= 1
    which window of the level below each of them is. Detached. No random draw.

    Inputs are the Splitter outputs *before* the first denoise. At k>1 the
    document positions and child IDs have already been expanded to k tokens.
    None when there is nothing to edit (no windows, or a level above the first without the
    source of the level below or without child ids)."""
    windows = all_sentence_vectors.detach()
    n, length, _ = windows.shape
    if not n:
        return None
    if layer.level > 0 and (lower_source is None or child_ids is None):
        # Never label a second whole-child draw as a recursive byte edit.
        return None

    device, k = windows.device, layer.k
    counts = num_sentences_per_doc
    offsets = counts.cumsum(0) - counts
    capacity = Config.MAX_DOC_LENGTHS[layer.level + 1]
    cols = torch.arange(capacity, device=device)[None, :]
    row_at = (offsets[:, None] + cols).masked_fill(cols >= counts[:, None], -1)
    item_starts = torch.arange(0, length, k, device=device)
    # Window overlap may have positive share. Require a *whole* owned item,
    # even when the Splitter has predicted a very soft boundary.
    owned = item_starts[None, :] + k <= (all_owned_end - all_bos_starts)[:, None]
    # Match _pack_for_next_level even if the incoming counts are uncapped.
    positions = torch.arange(n, device=device) - offsets[original_position[:, 0, 0]]
    owned &= (positions < capacity)[:, None]
    child_rows = byte_groups = None
    if layer.level == 0:
        ids = all_tokens
        # Exclude reserved tokens and unexchangeable UTF-8 lead bytes before
        # drawing, so they don't use up a window's two candidate positions.
        byte_groups = _byte_groups(ids)
        owned &= byte_groups >= 0
    else:
        doc, pos = original_position[:, ::k].unbind(-1)
        in_range = (pos >= 0) & (pos + k <= child_ids.shape[1])
        pos = pos.clamp(0, child_ids.shape[1] - 1)
        ids = child_ids[doc, pos] // k
        owned &= in_range & (ids >= 0)
        # A slot outside the packed range of the level below names no window of it (the clamped
        # position would name another child's).
        child_rows = lower_source.row_at[doc, pos // k].masked_fill(~in_range, -1)
        owned &= child_rows >= 0

    # Binary eligibility also makes the donor pool uniform over occurrences.
    weights = (owned & (all_p_exist_share[:, ::k] > 0.5)).float()
    return _Source(windows, is_real_inferred.detach(), weights, ids, byte_groups, child_rows,
                   row_at, lower_source)


@torch.no_grad()
def local_edit_codes(layer, source: _Source, rows: torch.Tensor, fine: torch.Tensor):
    """One edited code per window in `rows` [n], for the auxiliary decoder rows.

    A uniformly drawn owned item of the window is replaced by another real item of the batch
    (fine False), or, at levels >= 1 (fine True), one item INSIDE it is: one level down and no
    further. At level 0 both are one byte. The window keeps its boundaries and its existence.
    Returns unit codes [n, dim] (zero where no valid edit exists) and valid [n]."""
    codes, valid = _encode_edits(layer, source, rows, 1, fine_depth=1, fine=fine.reshape(-1, 1))
    return codes[:, 0], valid[:, 0]


@torch.no_grad()
def make_edit_negatives(
    layer, all_sentence_vectors, is_real_inferred, all_p_exist_share,
    all_bos_starts, all_owned_end, all_tokens, child_ids, original_position,
    num_sentences_per_doc, *, limit: int, count: int, lower: EditBank | None = None,
) -> EditBank | None:
    """Build a bounded per-occurrence bank before passing the codes up one level.

    Inputs as build_edit_source. Output is indexed like _pack_for_next_level, with empty
    slots masked out.
    """
    n = all_sentence_vectors.shape[0]
    if not n or count <= 0 or limit <= 0:
        return None
    if layer.level > 0 and (lower is None or child_ids is None):
        # Never label a second whole-child draw as a recursive byte edit.
        return None
    source = build_edit_source(
        layer, all_sentence_vectors, is_real_inferred, all_p_exist_share, all_bos_starts, all_owned_end,
        all_tokens, child_ids, original_position, num_sentences_per_doc,
        lower.source if lower is not None else None)
    weights, row_at, device = source.weights, source.row_at, source.windows.device
    # Draw by eligible item count without replacement. If fewer than limit
    # rows qualify, _draw in _encode_edits invalidates the empty ones.
    mass = weights.sum(-1)
    priority = mass / torch.empty_like(mass).exponential_().clamp_min_(1e-30)
    rows = priority.topk(min(n, limit), sorted=False).indices
    edits, ok = _encode_edits(layer, source, rows, count)
    # Invert the sparse draw and gather through the capped document map.
    # The extra entry maps row_at == -1 (padding) to the same all-zero
    # sentinel as unselected positions. No variable-sized GPU boolean gather.
    index = rows.new_full((n + 1,), rows.numel())
    index[rows] = torch.arange(rows.numel(), device=device)
    chosen = index[row_at]
    packed = F.pad(edits, (0, 0, 0, 0, 0, 1))[chosen]
    valid = F.pad(ok, (0, 0, 0, 1))[chosen]
    return EditBank(packed, valid, source)
