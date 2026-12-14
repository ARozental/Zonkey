import torch
import torch.nn.functional as F
from configs.default_config import Config
from utils.helper_functions import arc_cosine_similarity_seq


class _GatheredDot(torch.autograd.Function):
    """out[i, j] = a[i] . b[index[i, j]], in row chunks of `chunk`.

    torch.gather saves its whole input for backward, so gather(a @ b.T, index) kept every
    [rows, len(b)] similarity matrix alive until backward even when built in row chunks (level 0
    MLM at batch 36: ~3.7 GB per call). The backward only needs a, b and the index."""

    @staticmethod
    def forward(ctx, a, b, index, chunk):
        ctx.save_for_backward(a, b, index)
        ctx.chunk = chunk
        return torch.cat([torch.gather(a[s:s + chunk] @ b.t(), 1, index[s:s + chunk])
                          for s in range(0, a.shape[0], chunk)], dim=0)

    @staticmethod
    def backward(ctx, grad):
        a, b, index = ctx.saved_tensors
        c = ctx.chunk
        grad_a = torch.empty_like(a) if ctx.needs_input_grad[0] else None
        grad_b = torch.zeros_like(b) if ctx.needs_input_grad[1] else None
        for s in range(0, a.shape[0], c):
            g = grad.new_zeros(min(c, a.shape[0] - s), b.shape[0]).scatter_add_(1, index[s:s + c], grad[s:s + c])
            if grad_a is not None:
                grad_a[s:s + c] = g @ b
            if grad_b is not None:
                grad_b += g.t() @ a[s:s + c]
        return grad_a, grad_b, None, None


def gathered_dot(a, b, index, chunk=4096):
    """Dot products of the rows of a [n, d] with the rows of b [m, d] picked by index [n, k]:
    the values and gradients of torch.gather(a @ b.T, 1, index) without the [n, m] matrix."""
    if a.shape[0] == 0:
        return torch.gather(a @ b.t(), 1, index)
    return _GatheredDot.apply(a, b, index, chunk)


def _regression_blend(ce_per_pos, pos_cos, noise_level, regression_power):
    """Blend the contrastive CE with a direct cosine-regression target, weighted by
    t^power per sample. Negligible at low noise, dominant near t=1 (where contrastive
    is ~chance). ce_per_pos, pos_cos: (B, L); noise_level: (B,). Returns (B, L)."""
    if noise_level is None or regression_power is None:
        return ce_per_pos
    nl = noise_level.clamp(0.0, 1.0).reshape(-1, 1)
    w = nl ** float(regression_power)
    reg = 1.0 - pos_cos  # 0 when prediction points exactly at the target
    return (1.0 - w) * ce_per_pos + w * reg


def _token_path_ce(encoded_sequences, previous_denoised, W, original_tokens, splitter_existence_share):
    """Path term of the DDMM answer at level 0, per position (the March-June 2026 objective).

    The answer is classified among the characters, but every character w is represented by the point
    (1 - t) * previous + t * W[w] on the chord from the previous (noisier) answer to its embedding,
    with one t per window: the fraction at which the arc from the previous answer to the true
    characters comes closest to the answer. So an answer anywhere on the way from the previous answer
    to the truth scores about zero, an answer that is the previous answer again (t = 0, all points
    coincide) scores log V, and in between the term scores the direction of the move, not its length.
    Returns (ce [B, L], t [B])."""
    B, L, _ = encoded_sequences.shape
    _, _, optimal_t = arc_cosine_similarity_seq(
        previous_denoised, encoded_sequences, W[original_tokens], splitter_existence_share)
    t = optimal_t.view(B, 1, 1)
    one_minus_t = 1.0 - t
    E_norm = F.normalize(encoded_sequences, p=2, dim=-1)
    numer = one_minus_t * (E_norm * previous_denoised).sum(-1, keepdim=True) + t * torch.matmul(E_norm, W.t())
    denom_sq = ((one_minus_t ** 2) * (previous_denoised * previous_denoised).sum(-1, keepdim=True)
                + 2 * one_minus_t * t * torch.matmul(previous_denoised, W.t())
                + (t ** 2) * (W * W).sum(-1))
    sims = numer / torch.sqrt(denom_sq.clamp(min=Config.EPS ** 2))
    logits = 2 * torch.atanh(torch.clamp(sims, min=Config.EPS - 1, max=1 - Config.EPS))
    ce = F.cross_entropy(logits.reshape(B * L, -1), original_tokens.reshape(B * L), reduction='none')
    return ce.reshape(B, L), optimal_t


def _child_path_ce(denoised, previous_denoised, target_sequences, splitter_existence_share, sampled_indices, fake_neg_norm):
    """Path term of the DDMM answer at levels >= 1, per slot: the rule of _token_path_ce.

    Same candidates and same labels as the direct term (the true child, the other children drawn
    for it, the fake negatives); only the similarity changes. Every candidate c is represented by
    the point at fraction t of the arc from THIS slot's previous answer to c, with one t per window
    (the fraction at which the arcs to the true children come closest to the answers). So an answer
    anywhere on the way from its previous answer to the truth scores about zero, and the previous
    answer again (t = 0, all points coincide) scores log(1 + negatives): the term scores the
    direction of the move. (The March-June 2026 code put each negative on the arc from ITS OWN
    previous answer; a slot that had not moved was then far from every negative and scored as a hit,
    which pays for repeating the estimate.) Previous answers and children are compared as unit
    vectors. Returns (ce [N], t [batch])."""
    batch, seq_len, hidden = denoised.shape
    N = batch * seq_len
    prev_u = F.normalize(previous_denoised, p=2, dim=-1)
    targ_u = F.normalize(target_sequences, p=2, dim=-1)
    # Config.ARC_PATH_EXACT: the window's fraction t found on the arc, where this term scores (default:
    # on the chord, arc_cosine_similarity_seq).
    pos_sim, _, optimal_t = arc_cosine_similarity_seq(prev_u, denoised, targ_u, splitter_existence_share,
                                                      exact_arc=bool(getattr(Config, "ARC_PATH_EXACT", False)))
    d_n = F.normalize(denoised.reshape(N, hidden), p=2, dim=-1)
    prev_flat, targ_flat = prev_u.reshape(N, hidden), targ_u.reshape(N, hidden)
    t = optimal_t.view(batch, 1).repeat_interleave(seq_len, dim=0)          # (N, 1)
    d_prev = (d_n * prev_flat).sum(-1, keepdim=True)                        # answer . own previous answer

    def on_the_way(d_cand, prev_cand):
        """cos(answer, point at fraction t of the arc previous answer -> candidate), from the cosines
        of the answer and of the previous answer to the candidate."""
        omega = torch.acos(prev_cand.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        return (torch.sin((1.0 - t) * omega) * d_prev + torch.sin(t * omega) * d_cand) / torch.sin(omega)

    neg = on_the_way(gathered_dot(d_n, targ_flat, sampled_indices), gathered_dot(prev_flat, targ_flat, sampled_indices))
    if fake_neg_norm is not None:
        neg = torch.cat([neg, on_the_way(torch.matmul(d_n, fake_neg_norm.T), torch.matmul(prev_flat, fake_neg_norm.T))], dim=1)
    all_sim = torch.cat([pos_sim.reshape(N, 1), neg], dim=1)
    logits = 2 * torch.atanh(torch.clamp(all_sim, min=Config.EPS - 1, max=1 - Config.EPS))
    ce = F.cross_entropy(logits, torch.zeros(N, dtype=torch.long, device=denoised.device), reduction='none')
    return ce, optimal_t


def _path_metrics(metric_out, path_ce, optimal_t, splitter_existence_share):
    if metric_out is None:
        return
    with torch.no_grad():
        share = splitter_existence_share
        metric_out["path_ce"] = ((path_ce.detach().reshape(share.shape) * share).sum() / (share.sum() + Config.EPS)).detach()
        metric_out["path_t"] = optimal_t.detach().float().mean()


def calculate_token_loss(
    original_tokens,
    encoded_sequences,
    splitter_existence_share,
    token_embedding_layer,
    previous_denoised=None,
    full_reconstruction_ratio=0.85,
    noise_level=None,
    regression_power=None,
    sample_weight=None,
    detach_table=False,
    metric_out=None,
    metric_sample_weight=None,
    path_weight=None,
):
    # path_weight: with previous_denoised, the DDMM path term (see _token_path_ce) replaces this
    # share of the direct cross-entropy, per position, inside the current loss (weights, gate and
    # regression blend unchanged; metric_out["value"] stays the direct term alone). Without it
    # (None) a previous_denoised runs the old stand-alone branch below, kept for reference.
    # detach_table: the char table is a target here (generative passes, interface loss),
    # so this loss trains the decoder only and never moves the embeddings.
    # metric_out: optional dict; receives "value", the same loss (no grad) with
    # metric_sample_weight in place of sample_weight (the loss/progress metric).
    B, L, D = encoded_sequences.shape
    V = token_embedding_layer.weight.shape[0]
    BL = B * L
    device = encoded_sequences.device

    W = token_embedding_layer.weight  # (V, D)
    if detach_table:
        W = W.detach()
    true_ids = original_tokens.reshape(BL)

    if previous_denoised is not None and path_weight is None:
        # Get target embeddings for optimal_t computation
        target_embeddings = W[original_tokens]  # (B, L, D)

        # Sequence-level optimal t (shared across whole sequence)
        pos_sim, _, optimal_t = arc_cosine_similarity_seq(
            previous_denoised,
            encoded_sequences,
            target_embeddings,
            splitter_existence_share
        )

        # === SEGMENT LOSS (full-vocab using shared optimal_t) ===
        t = optimal_t.view(B, 1, 1)
        one_minus_t = 1.0 - t

        E_norm = F.normalize(encoded_sequences, p=2, dim=-1)

        E_dot_prev = (E_norm * previous_denoised).sum(-1, keepdim=True)
        E_dot_W = torch.matmul(E_norm, W.t())

        numer = one_minus_t * E_dot_prev + t * E_dot_W

        prev_norm_sq = (previous_denoised * previous_denoised).sum(-1, keepdim=True)
        prev_dot_W = torch.matmul(previous_denoised, W.t())
        W_norm_sq = (W * W).sum(-1)

        denom_sq = (one_minus_t ** 2) * prev_norm_sq + 2 * one_minus_t * t * prev_dot_W + (t ** 2) * W_norm_sq
        denom = torch.sqrt(denom_sq.clamp(min=Config.EPS ** 2))

        all_sims = numer / denom

        logits = 2 * torch.atanh(torch.clamp(all_sims, min=Config.EPS-1, max=1-Config.EPS))
        logits = logits.reshape(BL, V)

        segment_loss = F.cross_entropy(logits, true_ids, reduction='none')
        segment_loss = (segment_loss.reshape(B, L) * splitter_existence_share).sum() / (splitter_existence_share.sum() + Config.EPS)

        # === DIRECT FULL RECONSTRUCTION LOSS (no segment) ===
        E = encoded_sequences.reshape(BL, D)
        W_norm = F.normalize(W, p=2, dim=1)
        E_norm = F.normalize(E, p=2, dim=1)
        exact_sims = torch.matmul(E_norm, W_norm.t())
        direct_sims = 2 * torch.atanh(torch.clamp(exact_sims, min=Config.EPS-1, max=1-Config.EPS))
        direct_loss = F.cross_entropy(direct_sims, true_ids, reduction='none')
        direct_loss = (direct_loss.reshape(B, L) * splitter_existence_share).sum() / (splitter_existence_share.sum() + Config.EPS)

        # Always weighted average (when ratio=0 → pure segment, when ratio=1 → pure direct)
        total_loss = (1.0 - full_reconstruction_ratio) * segment_loss + full_reconstruction_ratio * direct_loss

        return total_loss, optimal_t

    else:
        # Clean full-vocab path (no previous_denoised) - unchanged
        E = encoded_sequences.reshape(BL, D)
        W_norm = F.normalize(W, p=2, dim=1)
        E_norm = F.normalize(E, p=2, dim=1)
        exact_sims = torch.matmul(E_norm, W_norm.t())
        sims = 2 * torch.atanh(torch.clamp(exact_sims, min=Config.EPS-1, max=1-Config.EPS))
        logits = sims
        direct_ce = F.cross_entropy(logits, true_ids, reduction='none').reshape(B, L)
        pos_cos = exact_sims.gather(1, true_ids.view(BL, 1)).squeeze(1).reshape(B, L)
        loss = _regression_blend(direct_ce, pos_cos, noise_level, regression_power)
        loss_ref = loss
        if previous_denoised is not None and path_weight:
            path_ce, path_t = _token_path_ce(encoded_sequences, previous_denoised, W, original_tokens, splitter_existence_share)
            loss = _regression_blend((1.0 - path_weight) * direct_ce + path_weight * path_ce, pos_cos, noise_level, regression_power)
            _path_metrics(metric_out, path_ce, path_t, splitter_existence_share)
        w = splitter_existence_share
        if sample_weight is not None:
            w = w * sample_weight.reshape(-1, 1).to(dtype=w.dtype)
        if metric_out is not None:
            with torch.no_grad():
                w_ref = splitter_existence_share
                if metric_sample_weight is not None:
                    w_ref = w_ref * metric_sample_weight.reshape(-1, 1).to(dtype=w_ref.dtype)
                metric_out["value"] = ((loss_ref.detach() * w_ref).sum() / (splitter_existence_share.sum() + Config.EPS)).detach()
        # Divide by un-gated existence so (1-t)^p actually shrinks the scalar, not just re-averages.
        loss = (loss * w).sum() / (splitter_existence_share.sum() + Config.EPS)
        return loss, None


def calculate_reconstruction_loss(
    denoised,
    is_real_inferred,
    target_sequences,
    splitter_existence_share,
    previous_denoised=None,
    sequence_weight=1,
    num_negatives=63,
    fake_negatives=None,
    full_reconstruction_ratio=0.85,
    noise_level=None,
    regression_power=None,
    sample_weight=None,
    extra_neg_sim=None,
    metric_out=None,
    metric_sample_weight=None,
    source_ids=None,
    path_weight=None,
    num_edit_negatives=0,
):
    # path_weight: as in calculate_token_loss; the path term is _child_path_ce and shares the
    # direct term's sampled negatives (combined with extra_neg_sim when DIRTY_EXTRA_NEGATIVES is on).
    # extra_neg_sim: optional [batch, seq_len, K] cosines of the prediction to extra negatives
    # (context guesses, mined neighbours), -1 where unavailable; appended after the fakes.
    # num_edit_negatives: trailing columns of extra_neg_sim for source-specific edits.
    # These train the prediction only. The learned ownership weights still see the
    # original CE, including any mined neighbours and guesses.
    # metric_out: optional dict; receives "value", the loss (no grad) without the extra
    # negatives and with metric_sample_weight in place of sample_weight (loss/progress).
    # source_ids: optional [batch, seq_len] id of the document position each target slot holds.
    # Windows overlap, so one child sits in the slots of several windows; a random negative
    # with the target's source id would be the target vector itself, and is redrawn.
    batch, seq_len, hidden = denoised.shape
    device = denoised.device
    
    denoised_flat = denoised.reshape(-1, hidden)
    target_flat = target_sequences.reshape(-1, hidden)
    is_real_flat = is_real_inferred.reshape(-1)
    
    N = batch * seq_len
    
    if N <= 1:
        return torch.tensor(0.0, device=device, requires_grad=True), None
    
    if previous_denoised is not None and path_weight is None:
        # === SEGMENT LOSS using sequence-level optimal_t for BOTH positive AND negatives ===
        pos_sim, _, optimal_t = arc_cosine_similarity_seq(
            previous_denoised,
            denoised,
            target_sequences,
            splitter_existence_share
        )
        pos_sim = pos_sim.reshape(-1)  # (N,)

        previous_flat = previous_denoised.reshape(-1, hidden)
        
        # Sample negatives
        sample_probs = is_real_flat.float() / (is_real_flat.float().sum() + Config.EPS)
        sampled_indices = torch.multinomial(
            sample_probs, N * num_negatives, replacement=True
        ).reshape(N, num_negatives)
        
        # Fix self-collisions
        self_indices = torch.arange(N, device=device).unsqueeze(1)
        collision_mask = (sampled_indices == self_indices)
        while collision_mask.any():
            num_collisions = collision_mask.sum().item()
            sampled_indices[collision_mask] = torch.multinomial(sample_probs, num_collisions, replacement=True)
            collision_mask = (sampled_indices == self_indices)
        
        # --- Memory-efficient dot products via matmul+gather ---
        # Instead of gathering (N, num_neg, hidden) tensors for neg_previous and neg_target,
        # precompute per-position scalars and use matmul for denoised dot products.
        denoised_norm_2d = F.normalize(denoised_flat, p=2, dim=-1)  # (N, hidden)

        # Per-position scalars (all shape (N_total,))
        prev_norms_sq_all = (previous_flat * previous_flat).sum(-1)  # ||prev_i||^2
        targ_norms_sq_all = (target_flat * target_flat).sum(-1)      # ||targ_i||^2
        prev_dot_targ_all = (previous_flat * target_flat).sum(-1)    # prev_i . targ_i

        # Denoised dot products via matmul + gather (avoids (N, num_neg, hidden) tensors)
        d_sim_prev_full = torch.matmul(denoised_norm_2d, previous_flat.T)  # (N, N)
        d_sim_targ_full = torch.matmul(denoised_norm_2d, target_flat.T)    # (N, N)

        d_dot_prev = torch.gather(d_sim_prev_full, 1, sampled_indices)     # (N, num_neg)
        d_dot_targ = torch.gather(d_sim_targ_full, 1, sampled_indices)     # (N, num_neg)
        del d_sim_prev_full, d_sim_targ_full

        # Gather scalar properties at sampled positions
        prev_norm_sq = prev_norms_sq_all[sampled_indices]    # (N, num_neg)
        targ_norm_sq = targ_norms_sq_all[sampled_indices]    # (N, num_neg)
        prev_dot_targ = prev_dot_targ_all[sampled_indices]   # (N, num_neg)

        # Append fake negatives
        if fake_negatives is not None and fake_negatives.shape[0] > 0:
            K = fake_negatives.shape[0]
            # For fakes: previous=fake, target=fake, so prev_dot_targ=||fake||^2, norms same
            fake_d_dot = torch.matmul(denoised_norm_2d, fake_negatives.T)  # (N, K)
            fake_norm_sq = (fake_negatives * fake_negatives).sum(-1)       # (K,)
            d_dot_prev = torch.cat([d_dot_prev, fake_d_dot], dim=1)
            d_dot_targ = torch.cat([d_dot_targ, fake_d_dot], dim=1)
            prev_norm_sq = torch.cat([prev_norm_sq, fake_norm_sq.unsqueeze(0).expand(N, -1)], dim=1)
            targ_norm_sq = torch.cat([targ_norm_sq, fake_norm_sq.unsqueeze(0).expand(N, -1)], dim=1)
            prev_dot_targ = torch.cat([prev_dot_targ, fake_norm_sq.unsqueeze(0).expand(N, -1)], dim=1)

        # Shared sequence-level optimal_t for all negatives
        t = optimal_t.view(batch, 1).repeat_interleave(seq_len, dim=0)  # (N, 1)
        one_minus_t = 1.0 - t

        numer = one_minus_t * d_dot_prev + t * d_dot_targ
        denom_sq = (one_minus_t ** 2) * prev_norm_sq + 2 * one_minus_t * t * prev_dot_targ + (t ** 2) * targ_norm_sq
        denom = torch.sqrt(denom_sq.clamp(min=Config.EPS ** 2))

        neg_sim = numer / denom  # (N, total_neg)

        # Segment-based contrastive loss
        all_sim = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        logits = 2 * torch.atanh(torch.clamp(all_sim, min=Config.EPS-1, max=1-Config.EPS))
        ce_loss = F.cross_entropy(logits, torch.zeros(N, dtype=torch.long, device=device), reduction='none')
        ce_loss = ce_loss.reshape(batch, seq_len)
        weighted_loss = ce_loss * splitter_existence_share * sequence_weight
        segment_loss = weighted_loss.sum() / (splitter_existence_share.sum() + Config.EPS)

        # === DIRECT (non-segment) contrastive loss ===
        # Only the positive changes to direct cosine; negatives reuse segment-interpolated neg_sim
        target_norm = F.normalize(target_flat, p=2, dim=-1)
        direct_pos_sim = torch.sum(denoised_norm_2d * target_norm, dim=-1)
        direct_all_sim = torch.cat([direct_pos_sim.unsqueeze(1), neg_sim], dim=1)
        direct_logits = 2 * torch.atanh(torch.clamp(direct_all_sim, min=Config.EPS-1, max=1-Config.EPS))
        direct_ce = F.cross_entropy(direct_logits, torch.zeros(N, dtype=torch.long, device=device), reduction='none')
        direct_ce = direct_ce.reshape(batch, seq_len)
        direct_weighted = direct_ce * splitter_existence_share * sequence_weight
        direct_loss = direct_weighted.sum() / (splitter_existence_share.sum() + Config.EPS)

        # Always weighted average (ratio=0 → pure segment with shared t)
        total_loss = (1.0 - full_reconstruction_ratio) * segment_loss + full_reconstruction_ratio * direct_loss

        return total_loss, optimal_t

    else:
        # No previous_denoised → regular contrastive (unchanged)
        denoised_norm = F.normalize(denoised_flat, p=2, dim=-1)
        target_norm = F.normalize(target_flat, p=2, dim=-1)
        
        pos_sim = torch.sum(denoised_norm * target_norm, dim=-1)

        sample_probs = is_real_flat.float() / (is_real_flat.float().sum() + Config.EPS)
        sampled_indices = torch.multinomial(
            sample_probs, N * num_negatives, replacement=True
        ).reshape(N, num_negatives)

        self_indices = torch.arange(N, device=device).unsqueeze(1)
        if source_ids is not None:
            src = source_ids.reshape(-1).to(device)

            def collisions(idx):
                return src[idx] == src.unsqueeze(1)   # includes idx == self
        else:
            def collisions(idx):
                return idx == self_indices
        collision_mask = collisions(sampled_indices)
        for _ in range(64):   # each round redraws only the colliding entries; a few rounds suffice
            if not bool(collision_mask.any()):
                break
            num_collisions = int(collision_mask.sum().item())
            sampled_indices[collision_mask] = torch.multinomial(sample_probs, num_collisions, replacement=True)
            collision_mask = collisions(sampled_indices)

        fake_neg_norm = None
        if fake_negatives is not None and fake_negatives.shape[0] > 0:
            fake_neg_norm = F.normalize(fake_negatives, p=2, dim=-1)

        labels = torch.zeros(N, dtype=torch.long, device=device)
        def contrastive_logits(d_n, t_n, extra):
            # Similarities at the sampled negatives only, never the N x N matrix (O(batch^2):
            # 1.4 GB at level 1 with batch 36, kept until backward by torch.gather).
            neg = gathered_dot(d_n, t_n, sampled_indices)
            if fake_neg_norm is not None:
                neg = torch.cat([neg, torch.matmul(d_n, fake_neg_norm.T)], dim=1)  # (N, K)
            if extra is not None:
                neg = torch.cat([neg, extra.reshape(N, -1).to(neg.dtype)], dim=1)
            pos = torch.sum(d_n * t_n, dim=-1)
            all_sim = torch.cat([pos.unsqueeze(1), neg], dim=1)
            return 2 * torch.atanh(torch.clamp(all_sim, min=Config.EPS-1, max=1-Config.EPS))

        share_ce = None
        if extra_neg_sim is not None and extra_neg_sim.shape[-1] > 0:
            # The extra negatives (context guesses, mined neighbours) are detached and take
            # most of the softmax mass. In one CE with the targets they would keep the pull of
            # each target (a real child code) toward the prediction and almost remove the push
            # between the in-batch targets, which squeezed the child level's codes (L0 nearest
            # neighbour ~6 deg instead of ~13 deg). So they only sharpen the prediction (targets
            # detached in that CE), and the child codes get the gradient of the in-batch CE
            # without them (prediction detached), exactly as before the extras existed. The
            # value is that of the CE with the extras.
            logits = contrastive_logits(denoised_norm, target_norm.detach(), extra_neg_sim)
            if num_edit_negatives:
                # Reuse the exact same draw for the original loss. An invalid
                # edit must have zero probability, even after the atanh clamp.
                base, edits = logits[:, :-num_edit_negatives], logits[:, -num_edit_negatives:]
                invalid = extra_neg_sim.reshape(N, -1)[:, -num_edit_negatives:] <= -1
                logits = torch.cat((base, edits.masked_fill(invalid, float("-inf"))), dim=-1)
                if splitter_existence_share.requires_grad:
                    share_ce = F.cross_entropy(base.detach(), labels, reduction="none")
            ce_direct = F.cross_entropy(logits, labels, reduction="none")
            child_logits = contrastive_logits(denoised_norm.detach(), target_norm, None)
            ce_child = F.cross_entropy(child_logits, labels, reduction="none")
            ce_plain = ce_child.detach()
            ce_loss = ce_direct + (ce_child - ce_plain)
        else:
            logits = contrastive_logits(denoised_norm, target_norm, None)
            ce_loss = F.cross_entropy(logits, labels, reduction="none")
            ce_plain = ce_loss.detach()
        if previous_denoised is not None and path_weight:
            path_ce, path_t = _child_path_ce(denoised, previous_denoised, target_sequences, splitter_existence_share,
                                             sampled_indices, fake_neg_norm)
            ce_loss = (1.0 - path_weight) * ce_loss + path_weight * path_ce
            if share_ce is not None:
                share_ce = (1.0 - path_weight) * share_ce + path_weight * path_ce.detach()
            _path_metrics(metric_out, path_ce, path_t, splitter_existence_share)

        pos_cos = pos_sim.reshape(batch, seq_len)
        direct_w = float(getattr(Config, "DIRECT_COSINE_WEIGHT", 0.0))

        def finish(ce, cos):
            ce = _regression_blend(ce.reshape(batch, seq_len), cos, noise_level, regression_power)
            # Absolute pull to the positive. atanh-InfoNCE logits are unbounded, but the
            # softmax still saturates once the positive beats easy negatives; (1-cos)
            # keeps a gradient all the way to the manifold.
            if direct_w != 0.0:
                ce = ce + direct_w * (1.0 - cos)
            return ce

        ce_loss = finish(ce_loss, pos_cos)
        w = splitter_existence_share * sequence_weight
        if sample_weight is not None:
            w = w * sample_weight.reshape(-1, 1).to(dtype=w.dtype)
        denom = splitter_existence_share.sum() + Config.EPS
        if share_ce is None:
            total_loss = (ce_loss * w).sum() / denom
        else:
            # Detaching edited codes alone still lets a hard edit train the
            # Splitter (and its input compressor) to reduce that slot's weight.
            # Route the old gradient through BOTH numerator and denominator.
            with torch.no_grad():
                share_ce = finish(share_ce, pos_cos)
            share_loss = (share_ce * w).sum() / denom
            total_loss = (ce_loss * w.detach()).sum() / denom.detach()
            total_loss = total_loss + (share_loss - share_loss.detach())

        if metric_out is not None:
            with torch.no_grad():
                w_ref = splitter_existence_share * sequence_weight
                if metric_sample_weight is not None:
                    w_ref = w_ref * metric_sample_weight.reshape(-1, 1).to(dtype=w_ref.dtype)
                ref = finish(ce_plain, pos_cos.detach())
                metric_out["value"] = ((ref * w_ref).sum() / (splitter_existence_share.sum() + Config.EPS)).detach()

        return total_loss, None
