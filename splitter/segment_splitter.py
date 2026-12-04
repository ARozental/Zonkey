import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models.transformer as transformer
from models.transformer import TransformerEncoder, EfficientLocalAttention, ff_ratio
from utils.helper_functions import inverse_sigmoid

from configs.default_config import Config

class LinearEncoder(nn.Module):
    def __init__(self, d_model, level):
        super().__init__()
        self.level = level
        self.cnn_features = 8
        
        # Local attention transformer
        self.transformer = TransformerEncoder(
            d_model=d_model,
            n_heads=Config.NUM_HEADS[level],
            d_ff=int(d_model * ff_ratio(level)),
            max_seq_len=Config.MAX_DOC_LENGTHS[level] * child_tokens(level),
            dropout=Config.DROPOUT,
            num_layers=1,
            window_size=Config.MAX_SEQ_LENGTHS[level]
        )
        
        # Multi-Scale Convolutional Encoder
        # We use multiple kernel sizes to capture both:
        # 1. Immediate local boundaries (punctuation, spacing) -> Small kernel
        # 2. Broader context (sentence length, recent splits) -> Large kernel derived from config
                
        
        self.conv_local = nn.Conv1d(d_model, self.cnn_features, kernel_size=3, padding=1)
        self.conv_mid = nn.Conv1d(d_model, self.cnn_features, kernel_size=5, padding=2)
        self.conv_long = nn.Conv1d(d_model, self.cnn_features, kernel_size=7, padding=3)
        self.conv_longer = nn.Conv1d(d_model, self.cnn_features, kernel_size=9, padding=4)


        # self.norm1 = nn.LayerNorm(d_model)
        # self.norm2 = nn.LayerNorm(d_model)
        self.activation = nn.GELU()
        
        # Mixer layer to combine branches
        # self.mixer = nn.Conv1d(d_model, d_model, kernel_size=1)
        
        self.proj = nn.Linear(d_model+4*self.cnn_features, 1)
        self.bias = nn.Parameter(torch.zeros(1),requires_grad=True)
        self.initial_bias = nn.Parameter(inverse_sigmoid(torch.tensor(2 * child_tokens(level) / Config.MAX_SEQ_LENGTHS[self.level],device=Config.DEVICE)),requires_grad=False)
        self.sqrt_d = math.sqrt(Config.D_MODEL[level])
    
    def forward(self, x):
        # x: [batch, seq_len, d_model] -> boundary probabilities [batch, seq_len]
        return self.probs(self.logits(x))

    def logits(self, x):
        """The boundary logit z of every position [batch, seq_len] (before MAX_BOS_PROB's scale)."""
        # Apply transformer with linear attention (mask-based)
        # Create existence mask (all True for now, can be modified if needed)
        existence_mask = torch.ones(x.shape[0], x.shape[1], device=x.device, dtype=torch.bool)
        x = self.transformer(x, existence_mask, is_linear=True)
        
        # Multi-scale block
        residual = x
        x_in = x.transpose(1, 2) # [B, D, L]
        
        # Parallel branches with 10 output channels each
        out_local = self.conv_local(x_in)   # [B, 10, L]
        out_mid = self.conv_mid(x_in)       # [B, 10, L]
        out_long = self.conv_long(x_in)     # [B, 10, L]
        out_longer = self.conv_longer(x_in) # [B, 10, L]
        
        # Concatenate all CNN features per position
        cnn_features = torch.cat([out_local, out_mid, out_long, out_longer], dim=1)  # [B, 40, L]
        cnn_features = self.activation(cnn_features)
        cnn_features_per_position = cnn_features.transpose(1, 2)  # [B, L, 40]
        
        # Concatenate CNN features to x
        x = torch.cat([x, cnn_features_per_position], dim=-1)  # [B, L, d_model + 40]
        
        x = self.proj(x)
        logits = self.initial_bias+(x+self.bias)/self.sqrt_d
        return logits.squeeze(-1)

    def probs(self, logits):
        # MAX_BOS_PROB: the largest boundary probability (None: 1 - EPS). A scale, not a clamp:
        # the gradient to the logits keeps its shape below the cap. The decoding module's boundary
        # head uses the same setting (ZonkeyLayer.compute_bos_probability).
        top = getattr(Config, "MAX_BOS_PROB", None)
        if top is None:
            return torch.sigmoid(logits)*(1-Config.EPS) + Config.EPS
        return torch.sigmoid(logits)*(float(top)-Config.EPS) + Config.EPS

def _per_level(value, level, default):
    """A config value that may be one number or a list with one entry per level."""
    if isinstance(value, (list, tuple)):
        value = value[level] if level < len(value) else value[-1]
    return default if value is None else float(value)


def _logit(p):
    return math.log(p / (1.0 - p))


def bos_logit_band_penalty(logits, decided):
    """Config.BOS_LOGIT_BAND [p_lo, p_hi] (None = off): a soft band for the Splitter's boundary logits.

    Outside it the sigmoid saturates and a boundary can no longer move. At 120k the non-boundary
    logits sat at medians -29.5 / -56 / -175 (levels 0 / 1 / 2, down to -232) and the boundaries'
    at +7.2 / +11.1 / +16.6. For an excess e beyond the edge (BOS_LOGIT_REG_WEIGHT = (w_lo, w_hi))
    the penalty is w * e^2 within BOS_LOGIT_REG_DELTA d logits of the edge and w * d * (2e - d)
    beyond (Huber), zero inside, averaged over the positions the Splitter decides (`decided`: on
    the text, not the forced first position, child starts only). So the pull is 2 w e near the
    band (no kink at the edge, a resting place a little outside it where the pull of the losses
    meets the penalty's) and at most 2 w d far out: a pure square would have pulled a logit at -200
    with 0.8 per position, through the Splitter's input into the level below's codes as well.
    Far out the losses' own pull is nil (sigmoid slope e^-56 and below), so even the capped pull
    sets the direction there. The weights are per position against the boundary price, which pulls
    a non-boundary down by COMPRESSION_PENALTY * p(1 - p), about 0.0005-0.002 at p = 0.001.
    Returns (penalty, share of positions above, share below, mean excess above, mean excess
    below) or None."""
    band = getattr(Config, "BOS_LOGIT_BAND", None)
    if band is None:
        return None
    w_lo, w_hi = (float(w) for w in getattr(Config, "BOS_LOGIT_REG_WEIGHT", (0.002, 0.02)))
    d = float(getattr(Config, "BOS_LOGIT_REG_DELTA", 1.0))
    z = logits.float()
    below = F.relu(_logit(float(band[0])) - z)
    above = F.relu(z - _logit(float(band[1])))

    def huber(e):
        return torch.where(e <= d, e.pow(2), d * (2.0 * e - d))

    m = decided.to(z.dtype)
    n = m.sum().clamp_min(1.0)
    penalty = ((w_lo * huber(below) + w_hi * huber(above)) * m).sum() / n
    with torch.no_grad():
        is_above, is_below = (above > 0).to(z.dtype) * m, (below > 0).to(z.dtype) * m
        share_above, share_below = is_above.sum() / n, is_below.sum() / n
        depth_above = (above * is_above).sum() / is_above.sum().clamp_min(1.0)
        depth_below = (below * is_below).sum() / is_below.sum().clamp_min(1.0)
    return penalty, share_above, share_below, depth_above, depth_below


def missed_boundary(level):
    """MISSED_BOUNDARY s of a level (0 = off): the probability with which a boundary is treated as
    missed where the decoding module's training targets are built. A window then survives a
    position of boundary probability p with probability 1 - (1 - s) p, so its existence is 1 on its
    unit, s behind one certain boundary, s^2 behind two. Used for the ownership shares (forward)
    and for the existence label (missed_boundary_probs); the Compressor reads the Splitter's own
    existence."""
    s = _per_level(getattr(Config, "MISSED_BOUNDARY", None), level, 0.0)
    return min(max(s, 0.0), 0.5)


def child_tokens(level):
    """Tokens per child at `level`: a child (one code of level-1, CV x d values) is read as
    CV[level-1] * D[level-1] / D[level] consecutive tokens of width D[level] (1 when the level
    widens by CV, CV when it keeps the width). Level 0 reads one character per token."""
    if level == 0:
        return 1
    total = Config.COMPRESSION_VECTORS[level - 1] * Config.D_MODEL[level - 1]
    assert total % Config.D_MODEL[level] == 0, f"level {level}: child code {total} not a multiple of D_MODEL {Config.D_MODEL[level]}"
    return total // Config.D_MODEL[level]


class SegmentSplitter(nn.Module):
    def __init__(self, level, max_num_sentences=70):
        super().__init__()
        self.level = level
        self.d_model = Config.D_MODEL[level]
        # Positions are tokens; a level with k tokens per child places boundaries only at child
        # starts (multiples of k) and every length below is in tokens (multiples of k).
        self.k = child_tokens(level)
        self.max_seq_len = Config.MAX_DOC_LENGTHS[level] * self.k
        self.max_sentence_length = Config.MAX_SEQ_LENGTHS[level]
        assert self.max_sentence_length % self.k == 0, "MAX_SEQ_LENGTHS (tokens) must be a multiple of the child tokens"
        min_len = getattr(Config, "MIN_SEGMENT_LENGTH", [None] * (level + 1))
        min_len = min_len[level] if level < len(min_len) else None
        self.min_sentence_length = int(min_len) if min_len is not None else Config.COMPRESSION_VECTORS[level] * self.k
        self.max_num_sentences = max_num_sentences #per batch
        # Per-document cap: a document never needs more segments than the level above
        # consumes (MAX_DOC_LENGTHS[level+1]); the old `// 2` cap let two long documents
        # fill the batch cap and silently dropped the third.
        if level + 1 < len(Config.MAX_DOC_LENGTHS):
            self.max_sentences_per_doc = max(1, min(int(Config.MAX_DOC_LENGTHS[level + 1]), max_num_sentences))
        else:
            self.max_sentences_per_doc = max(1, max_num_sentences // max(1, int(Config.BATCH_SIZE)))
        self.force_max_segments = False
        self.last_logit_band = None   # set by forward (Config.BOS_LOGIT_BAND)

        self.bos_classifier = LinearEncoder(self.d_model, level)

    def compute_mean_p_no_bos_patch(self,bos_probs, is_real_position, max_patch_length):
        """
        Computes the mean probability over specific starting positions that a patch of `patch_length` positions
        has no 'bos' selected. The starting positions must satisfy:
        - Position s >= 0
        - is_real_position[s] == 1
        - Number of real positions from s onwards >= patch_length + 1

        Given that is_real_position is a prefix of 1s followed by 0s starting with 1.

        Args:
            bos_probs (torch.Tensor): Tensor of shape (B, L) with probabilities 0 < p < 1.
            is_real_position (torch.Tensor): Float tensor of shape (B, L) with 0 or 1 indicating real positions.

        Returns:
            torch.Tensor: Scalar mean probability over all eligible starting positions
            in the entire batch.
        """
        # Force float32 for log1p+cumsum+exp to avoid float16 underflow
        log_x = torch.log1p(-bos_probs.float().clamp(max=1-Config.EPS))  # log(1 - p), shape (B, L)
        B, L = log_x.shape
        pl = max_patch_length #patch length
        
        valid_len = L - pl + 1
        # Assumed valid_len > 0
        
        prefix_log = torch.zeros(B, L + 1, dtype=log_x.dtype, device=log_x.device)
        prefix_log[:, 1:] = torch.cumsum(log_x, dim=1)
        
        log_num = prefix_log[:, pl : pl + valid_len]
        log_den = prefix_log[:, :valid_len]
        log_p = log_num - log_den
        p = torch.exp(log_p)  # (B, valid_len)
        
        # Compute sequence lengths
        seq_lens = torch.sum(is_real_position, dim=1)  # (B,)
        
        # Indices for starting positions
        device = bos_probs.device
        s_indices = torch.arange(valid_len, device=device)  # (valid_len,)
        
        # Number of real positions from s onwards: max(0, seq_len - s)
        sum_ge_s = (seq_lens[:, None] - s_indices[None, :]).clamp(min=0)  # (B, valid_len)
        
        # Mask for eligible starting positions
        mask = (s_indices[None, :] >= 0) & (s_indices[None, :] < seq_lens[:, None]) & (sum_ge_s >= pl + 1)
        
        # Compute mean per batch
        masked_p = p * mask.float()
        sum_selected = torch.sum(masked_p)
        counts = torch.sum(mask.float())
        mean_p = sum_selected / counts.clamp(min=1e-9)  # Avoid division by zero
        
        return mean_p
    
    def compute_mean_p_short_sentence(self, bos_probs, is_real_position, min_length):
        """
        Computes the mean probability over specific starting positions that a sentence
        is shorter than `min_length`.

        This is implemented as 1 - P(no BOS in the next `min_length - 1`
        positions), using the same sliding-window log-space product as
        `compute_mean_p_no_bos_patch`.

        Args:
            bos_probs (torch.Tensor): Tensor of shape (B, L) with probabilities 0 < p < 1.
            is_real_position (torch.Tensor): Float tensor of shape (B, L) with 0 or 1.

        Returns:
            torch.Tensor: Scalar mean probability over all eligible starting positions.
        """
        # Force float32 for log1p+cumsum+exp to avoid float16 underflow
        log_x = torch.log1p(-bos_probs.float().clamp(max=1-Config.EPS))  # log(1 - p), shape (B, L)
        B, L = log_x.shape

        # We look at the next (min_sentence_length - 1) positions *after* a start,
        # so the window length here is min_sentence_length - 1 and starts at s+1.
        pl = max(min_length - 1, 1)

        # For window [s+1, s+pl], we need s+pl <= L-1 -> s <= L-pl-1
        valid_len = L - pl
        if valid_len <= 0:
            return torch.zeros((), dtype=log_x.dtype, device=log_x.device)

        prefix_log = torch.zeros(B, L + 1, dtype=log_x.dtype, device=log_x.device)
        prefix_log[:, 1:] = torch.cumsum(log_x, dim=1)

        # Window [s+1, s+pl] -> prefix indices [s+1, s+pl+1)
        s_indices = torch.arange(valid_len, device=bos_probs.device)  # (valid_len,)
        start_pos = s_indices + 1
        end_pos = start_pos + pl

        log_num = prefix_log[:, end_pos]
        log_den = prefix_log[:, start_pos]
        log_p_no_bos = log_num - log_den
        p_no_bos = torch.exp(log_p_no_bos)  # (B, valid_len)

        # Probability that there *is* a BOS in the window (sentence shorter than min length)
        p_short = 1.0 - p_no_bos

        # Compute sequence lengths from is_real_position prefix
        seq_lens = torch.sum(is_real_position, dim=1)  # (B,)

        # Number of real positions from s onwards: max(0, seq_len - s)
        sum_ge_s = (seq_lens[:, None] - s_indices[None, :]).clamp(min=0)  # (B, valid_len)

        # Mask for eligible starting positions: s >= 0, within real prefix, and with
        # enough real tokens to cover the window plus at least one extra token
        mask = (s_indices[None, :] >= 0) & (s_indices[None, :] < seq_lens[:, None]) & (sum_ge_s >= pl + 1)
        
        # Weight by probability of starting a sentence at s
        # We only care if a sentence is short IF a sentence actually starts there
        start_probs = bos_probs[:, :valid_len]
        
        masked_p = p_short * start_probs * mask.float()
        sum_selected = torch.sum(masked_p)
        
        counts = torch.sum(start_probs * mask.float())
        mean_p_short = sum_selected / counts.clamp(min=1e-9)

        return mean_p_short
    

    def compute_is_bos_extra(self,is_bos_by_random, is_real_position):
        """
        Computes is_bos_extra <B, L> to add extra sentence starts using a greedy approach
        to ensure that there are no runs of more than `patch_length - 1` consecutive real positions
        without a sentence start in the final is_bos = is_bos_by_random | is_bos_extra.

        Assumes is_real_position is a prefix of 1s followed by 0s starting with 1 in each batch element,
        and that position 0 is already a BOS in is_bos_by_random where applicable.

        This implementation uses one Python loop over the batch dimension with vectorized operations inside,
        minimizes CPU/GPU syncs to one upfront transfer, and avoids all per-iteration syncs.

        Args:
            is_bos_by_random (torch.Tensor): Boolean tensor <B, L> of randomly selected starts.
            is_real_position (torch.Tensor): Float tensor <B, L> with 0 or 1 for real positions.
            patch_length (int): Maximum allowed patch length (default: 16).

        Returns:
            torch.Tensor: Boolean tensor <B, L> indicating extra starts added.
        """
        B, L = is_bos_by_random.shape
        device = is_bos_by_random.device
        dtype = is_bos_by_random.dtype
        is_bos_extra = torch.zeros(B, L, dtype=dtype, device=device)
        
        seq_lens = torch.sum(is_real_position, dim=1).long()
        seq_lens_cpu = seq_lens.cpu().tolist()
        
        pl = self.max_sentence_length
        pl1 = pl  # Adjusted to pl for max consecutive False = pl - 1
        fixed_max_k = (L // pl1) + 1  # Safe upper bound
        
        for b in range(B):
            sl = seq_lens_cpu[b]
            if sl == 0:
                continue
            
            random_bos = is_bos_by_random[b, :sl]
            
            # Bos positions within real prefix
            bos_pos = torch.nonzero(random_bos).flatten()
            
            # Extend with sl to handle last gap
            extended_pos = torch.cat([bos_pos, torch.tensor([sl], dtype=torch.long, device=device)])
            
            prevs = extended_pos[:-1]
            nexts = extended_pos[1:]
            
            dists = nexts - prevs
            
            # Compute number of extras per gap
            ks = (dists.float() / pl1).ceil().long() - 1
            ks = ks.clamp(min=0)
            
            # Generate add positions (mask handles if none needed)
            arange_k = torch.arange(1, fixed_max_k + 1, device=device)  # (fixed_max_k,)
            offsets = pl1 * arange_k[None, :]  # (1, fixed_max_k)
            prevs_rep = prevs[:, None]  # (num_gaps, 1)
            add_pos = prevs_rep + offsets  # (num_gaps, fixed_max_k)
            mask = arange_k[None, :] <= ks[:, None]  # (num_gaps, fixed_max_k)
            valid_add_pos = add_pos[mask]  # (total_adds,)
            # Filter out positions that would be out of bounds (beyond actual sequence length)
            valid_add_pos = valid_add_pos[valid_add_pos < sl]
            is_bos_extra[b, valid_add_pos] = True
        
        return is_bos_extra

    def bos_probabilities(self, input_sequence, is_real_position, with_logits=False):
        """Per-position BOS probabilities [batch, seq_len] (the first position certain, only child
        starts at k > 1, 0 on padding) and the child-start mask (None at k = 1). with_logits: also
        the classifier's logits (None for a classifier without them)."""
        full_seq_len = input_sequence.shape[1]
        logits = None
        clf = self.bos_classifier
        if with_logits and hasattr(clf, "logits") and hasattr(clf, "probs"):
            logits = clf.logits(input_sequence)
            bos_probs = clf.probs(logits)
        else:
            bos_probs = clf(input_sequence)   # [batch, full_seq_len]
        if self.force_max_segments:
            bos_probs = torch.ones_like(bos_probs)
        bos_probs[:, 0] = 1
        bos_probs = torch.clip(bos_probs, Config.EPS, 1 - Config.EPS)
        child_start = None
        if self.k > 1:
            # Boundaries only between children: the other tokens of a child never start a window.
            child_start = (torch.arange(full_seq_len, device=bos_probs.device) % self.k == 0).unsqueeze(0)
            bos_probs = torch.where(child_start, bos_probs, torch.full_like(bos_probs, Config.EPS))
        if with_logits:
            return bos_probs * is_real_position, child_start, logits
        return bos_probs * is_real_position, child_start

    @staticmethod
    def sampling_probs(bos_probs, logits, is_real_position):
        """The probabilities a training step draws its boundaries from: bos_probs itself, or, given
        logits (Config.BOS_SAMPLE_LOGIT_SCALE s), sigmoid(s * z) on the text (no gradient)."""
        if logits is None:
            return bos_probs
        scale = float(getattr(Config, "BOS_SAMPLE_LOGIT_SCALE", None) or 1.0)
        return torch.sigmoid(scale * logits.detach().float()) * is_real_position

    @staticmethod
    def window_bos_probs(bos_probs, original_position, window_is_real):
        """The windows' BOS probabilities exactly as forward() lays them out, from per-position
        ones: window token j is document position original_position[w, j]; 1 - 1e-6 past the text."""
        pos = original_position[..., 1].clamp(max=bos_probs.shape[1] - 1)
        win = bos_probs[original_position[..., 0], pos]
        return torch.where(window_is_real > 0.5, win, torch.full_like(win, 1.0 - 1e-6))

    def missed_boundary_probs(self, window_bos_probs, window_is_real):
        """The windows' BOS probabilities as the decoding module's existence label reads them.
        On the text, every boundary is missed with probability s (MISSED_BOUNDARY): p -> (1 - s) p.
        Past the text the window must stop existing: the label stops it as hard as the decoding
        module's boundary head can, MAX_BOS_PROB (ZonkeyLayer.compute_bos_probability scales the
        head by it), so 1 - 1e-6 there would be a target the head cannot reach. The Compressor
        and the ownership shares keep the hard stop. Both settings off: unchanged."""
        s = missed_boundary(self.level)
        top = getattr(Config, "MAX_BOS_PROB", None)
        if s <= 0.0 and top is None:
            return window_bos_probs
        on_text = window_is_real > 0.5
        label = window_bos_probs * (1.0 - s) if s > 0.0 else window_bos_probs
        past = window_bos_probs if top is None else window_bos_probs.clamp(max=float(top))
        return torch.where(on_text, label, past)

    def forward(self, input_sequence, is_real_position, deterministic=False, input_tokens=None):
        batch_size, full_seq_len, _ = input_sequence.shape

        # BOS_LOGIT_BAND: the penalty on logits outside the band, kept for the layer to add to its
        # losses (last_logit_band; None when off or under force_max_segments).
        # BOS_SAMPLE_LOGIT_SCALE: see the sampling below.
        self.last_logit_band = None
        band = getattr(Config, "BOS_LOGIT_BAND", None) is not None and not self.force_max_segments
        sample_scale = getattr(Config, "BOS_SAMPLE_LOGIT_SCALE", None)
        sharpen = sample_scale is not None and not deterministic and not self.force_max_segments
        logits = None
        if band or sharpen:
            bos_probs, child_start, logits = self.bos_probabilities(input_sequence, is_real_position, with_logits=True)
            if band and logits is not None:
                decided = (is_real_position > 0.5).clone()
                decided[:, 0] = False
                if child_start is not None:
                    decided = decided & child_start
                # The band conditions the classifier's own weights. Its gradient must not reach the
                # input (the codes of the level below, or level 0's character embeddings), so it is
                # taken on the classifier run again on a detached copy of the input: the same
                # values, one more classifier pass while training.
                band_logits = logits
                if torch.is_grad_enabled() and input_sequence.requires_grad:
                    band_logits = self.bos_classifier.logits(input_sequence.detach())
                self.last_logit_band = bos_logit_band_penalty(band_logits, decided)
        else:
            bos_probs, child_start = self.bos_probabilities(input_sequence, is_real_position)

        device = input_sequence.device
        max_sentence_length = self.max_sentence_length
        
        # Random sampling for BOS
        if deterministic:
            my_random = torch.zeros_like(bos_probs) + 0.5
        else:
            my_random = torch.rand_like(bos_probs)
        my_random[:, 0] = 0  # Forces the first token to be BOS
        # BOS_SAMPLE_LOGIT_SCALE s (None = sample from bos_probs, as always): the windows of this
        # step are drawn from sigmoid(s * z), the classifier's own logit sharpened and without
        # MAX_BOS_PROB's scale. Everything differentiable (existence, shares, the price, the patch
        # and short-unit terms) still reads bos_probs; only which boundaries this step trains on
        # changes. s = 2: p = 0.99 is taken with 0.9999, p = 0.001 with 1e-6, p = 0.5 stays 0.5. So
        # a confident boundary is no longer skipped one time in 50-100 (the skipped unit's
        # characters kept about 3% of their loss weight under SHARE_TOTAL_FLOOR 0.5, and the level
        # above lost that child), and the band's floor at 0.001 does not cut words at random.
        sample_probs = self.sampling_probs(bos_probs, logits if sharpen else None, is_real_position)
        is_bos_by_random = my_random < sample_probs
        if child_start is not None:
            is_bos_by_random = is_bos_by_random & child_start

        patch_loss = self.compute_mean_p_no_bos_patch(bos_probs, is_real_position, max_sentence_length)
        patch_loss = patch_loss + self.compute_mean_p_no_bos_patch(bos_probs, is_real_position, max_sentence_length+1)
        patch_loss = patch_loss + self.compute_mean_p_no_bos_patch(bos_probs, is_real_position, max_sentence_length+2)
        is_bos_extra = self.compute_is_bos_extra(is_bos_by_random, is_real_position)

        # Mean probability that a sentence is shorter than self.min_sentence_length
        # (terms for min, min-1, min-2; a "shorter than 1" term would penalize every BOS,
        # so lengths below 2 are skipped, which only matters for MIN_SEGMENT_LENGTH < 4).
        short_sentence_loss = bos_probs.new_zeros(())
        for min_len in (self.min_sentence_length, self.min_sentence_length - 1, self.min_sentence_length - 2):
            if min_len >= 2:
                short_sentence_loss = short_sentence_loss + self.compute_mean_p_short_sentence(bos_probs, is_real_position, min_len)

        # Combine BOS markers
        attention_mask = is_real_position > 0.5
        is_bos = (is_bos_by_random | is_bos_extra) & attention_mask
        is_bos[:, -max_sentence_length:] = False
        is_bos[:, 0] = True  
        
        # Initialize outputs
        num_sentences_per_doc = torch.zeros(batch_size, dtype=torch.long, device=device)
        num_main_per_doc = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        # PASS 1: Count sentences and plan
        # Calculate max sentences allowed per document
        max_sentences_per_doc_limit = self.max_sentences_per_doc
        
        planned_docs = [] # List of tuples: (batch_index, bos_positions_subset)
        total_num_sentences = 0
        
        for b in range(batch_size):
            # Find BOS positions
            bos_positions = torch.nonzero(is_bos[b], as_tuple=False).view(-1)
            num_sent_b = len(bos_positions)
            
            if num_sent_b == 0:
                continue
                
            # Enforce per-document cap
            # Take the first K sentences as requested ("first ... of the first doc")
            num_to_take = min(num_sent_b, max_sentences_per_doc_limit)
            
            # Check global cap
            if total_num_sentences + num_to_take > self.max_num_sentences:
                # If we can't fit the full truncated doc, we stop completely
                # as per user request: "as we have reached max_docs, we do not continue"
                break
                
            # Keep the FULL BOS list: the ownership shares must be normalized over every
            # window of the document, including the ones the cap drops (see PASS 2).
            planned_docs.append((b, bos_positions, num_to_take))
            num_sentences_per_doc[b] = num_to_take
            num_main_per_doc[b] = num_to_take
            total_num_sentences += num_to_take

        # Pre-allocate output tensors
        # We avoid torch.cat by allocating exactly what we need
        if total_num_sentences > 0:
            all_sentence_vectors = torch.empty(total_num_sentences, max_sentence_length, self.d_model, device=device, dtype=input_sequence.dtype)
            all_sentence_bos_probs = torch.empty(total_num_sentences, max_sentence_length, device=device, dtype=bos_probs.dtype)
            all_sentence_is_real = torch.empty(total_num_sentences, max_sentence_length, device=device, dtype=is_real_position.dtype)
            all_p_exist_share = torch.empty(total_num_sentences, max_sentence_length, device=device, dtype=bos_probs.dtype)
            all_bos_starts = torch.empty(total_num_sentences, dtype=torch.long, device=device)
            all_owned_end = torch.empty(total_num_sentences, dtype=torch.long, device=device)
            original_position = torch.empty(total_num_sentences, max_sentence_length, 2, dtype=torch.long, device=device)

            if input_tokens is not None:
                all_tokens_out = torch.empty(total_num_sentences, max_sentence_length, dtype=torch.long, device=device)
            else:
                all_tokens_out = None
        else:
            # Handle empty case
            all_sentence_vectors = torch.empty(0, max_sentence_length, self.d_model, device=device)
            all_sentence_bos_probs = torch.empty(0, max_sentence_length, device=device)
            all_sentence_is_real = torch.empty(0, max_sentence_length, device=device)
            all_p_exist_share = torch.empty(0, max_sentence_length, device=device)
            all_bos_starts = torch.empty(0, dtype=torch.long, device=device)
            all_owned_end = torch.empty(0, dtype=torch.long, device=device)
            all_tokens_out = torch.empty(0, max_sentence_length, dtype=torch.long, device=device) if input_tokens is not None else None
            original_position = torch.empty(0, max_sentence_length, 2, dtype=torch.long, device=device)
            bos_per_position = torch.tensor(0.0, device=device)

        # PASS 2: Fill tensors
        current_idx = 0
        for b, bos_all, num_sent_b in planned_docs:
            bos_positions = bos_all[:num_sent_b]

            # Extract sentences using advanced indexing
            local_indices = torch.arange(max_sentence_length, device=device)
            global_all = bos_all.unsqueeze(1) + local_indices  # [num_all, max_len], every window of the doc
            valid_all = global_all < full_seq_len
            pos_all = global_all.clamp(0, full_seq_len - 1)
            global_positions = global_all[:num_sent_b]  # kept windows
            valid = valid_all[:num_sent_b]
            pos_clamped = pos_all[:num_sent_b]

            # Slice for direct assignment
            idx_slice = slice(current_idx, current_idx + num_sent_b)

            # Fill pre-allocated tensors directly
            all_sentence_vectors[idx_slice] = input_sequence[b][pos_clamped, :]

            # Use temporary variables to avoid in-place modification of tensors used in gradients
            temp_bos_all = bos_probs[b][pos_all]
            temp_bos_probs = temp_bos_all[:num_sent_b]
            temp_is_real = is_real_position[b][pos_clamped]

            if input_tokens is not None:
                sentence_tokens = input_tokens[b][pos_clamped]
                sentence_tokens = sentence_tokens.masked_fill(~valid, 0)
                all_tokens_out[idx_slice] = sentence_tokens

            # Calculate p_exist in log space using temp variables, for EVERY window of the
            # document. Ownership shares are normalized over all windows: when the per-doc cap
            # drops the tail windows, the last kept window would otherwise get share ~1 on ~20
            # positions that belong to the next (dropped) window, i.e. full-weight training on
            # text its code barely sees.
            # SOFT_BOUNDARY_SHARE (one number or one per level, default 1e-4 = the old clamp): the
            # part of a window's existence that survives one certain boundary when the ownership
            # shares are computed. At s, the next unit's characters are shared 1 : s between
            # their own window and the previous one (s^2 for the one before), so every window is
            # trained on the text behind its unit with weight about s, and every character's
            # shares still sum to one. The existence label of the decoding module and the
            # Compressor's attention bias do not use this value.
            soft = min(max(_per_level(getattr(Config, "SOFT_BOUNDARY_SHARE", None), self.level, 1e-4), 1e-7), 0.5)
            miss = missed_boundary(self.level)
            # Force float32 for log1p+cumsum+exp to avoid float16 underflow
            if miss > 0.0:
                # MISSED_BOUNDARY: the same existence the decoding module's label uses
                # (missed_boundary_probs), 1 - (1 - s) p per position.
                log_one_minus_probs = torch.log1p(-(temp_bos_all.float() * (1.0 - miss)).clamp(min=0.0001))
            else:
                log_one_minus_probs = torch.log1p(-temp_bos_all.float().clamp(max=1.0 - soft, min=0.0001))
            log_one_minus_probs[:, 0] = 0
            log_p_exist = torch.cumsum(log_one_minus_probs, dim=1)
            p_exist_all = torch.exp(log_p_exist)
            p_exist_all = p_exist_all.masked_fill(~valid_all, 0)
            p_exist = p_exist_all[:num_sent_b]

            # Vectorized p_exist_share
            p_exist_sum = torch.zeros(full_seq_len, device=device, dtype=p_exist_all.dtype)
            flat_pos = global_all.view(-1)
            flat_p = p_exist_all.view(-1)
            flat_valid = valid_all.view(-1)

            # This uses atomic adds, safe for overlapping positions
            p_exist_sum.index_add_(0, flat_pos[flat_valid], flat_p[flat_valid])

            # Owned span of each kept window: up to the next sampled window start in the
            # document's FULL BOS list, at most one window long, never past the real text.
            real_len_b = int(is_real_position[b].sum())
            next_start = torch.cat([bos_all[1:], torch.tensor([real_len_b], device=device, dtype=bos_all.dtype)])[:num_sent_b]
            owned_end = torch.minimum(next_start, bos_positions + max_sentence_length).clamp(max=real_len_b)
            all_owned_end[idx_slice] = torch.maximum(owned_end, bos_positions + 1)

            # SHARE_TOTAL_FLOOR: a token that no window of the document believes in is owned
            # by no one. Without the floor the last kept window gets share ~1 on every token
            # behind its boundary that nothing else covers, at an existence of 1e-4: no window
            # may start in the last max_sentence_length positions of the buffer, so in a
            # document cut at the buffer end the last ~20 characters have no owner.
            # MEASURED 2026-11-26: that accident was what taught level 0 to spell the text behind
            # its unit. On the 1,024-character documents the PC's loader workers produce (10 of 16
            # are cut at the buffer end) the old rule put 0.98% of level 0's loss weight behind
            # the unit; a floor of 0.01 leaves 0.017%, and 5k steps later the decoding module no
            # longer spelled that text (existence estimate behind the unit 0.04 -> 0.005). So a
            # floor at level 0 needs SOFT_BOUNDARY_SHARE (above) or it removes the tail's teacher.
            p_exist_totals = p_exist_sum[pos_clamped]
            share_floor = _per_level(getattr(Config, "SHARE_TOTAL_FLOOR", 0.0), self.level, 0.0)   # number or per level
            p_exist_share = p_exist / p_exist_totals.clamp_min(max(share_floor, 1e-10))
            p_exist_share = p_exist_share.masked_fill(~valid, 0)
            
            all_p_exist_share[idx_slice] = p_exist_share
            
            # Apply masks out-of-place and then assign to the final tensor
            # This avoids modifying tensors that might be needed for backward pass.
            # Past the end of the document the segment must stop existing: a (near-)certain
            # BOS there makes the cumulative existence (the decoder's BOS label and the
            # existence weights used by compress) drop to ~0. With bos=0 it held its last
            # value while the content weight was 0, i.e. it trained "keep existing, with
            # untrained content" on every window that crosses a document end. 1-1e-6, not
            # 1, keeps log1p finite (an exact 1 gives -inf in the cumsum and NaN gradients).
            real_here = valid & (temp_is_real > 0.5)
            all_sentence_bos_probs[idx_slice] = torch.where(
                real_here, temp_bos_probs, torch.full_like(temp_bos_probs, 1.0 - 1e-6))
            all_sentence_is_real[idx_slice] = temp_is_real.masked_fill(~valid, 0)
            
            # Create original_position tensor
            batch_ids = torch.full((num_sent_b, max_sentence_length), b, dtype=torch.long, device=device)
            # stack creates new tensor, then we assign
            original_position[idx_slice] = torch.stack([batch_ids, global_positions], dim=2)
            
            all_bos_starts[idx_slice] = bos_positions
            
            current_idx += num_sent_b

        if total_num_sentences > 0:
            # Boundary rate per child (per position at k = 1): only child starts can be boundaries.
            counted = is_real_position[:, 1:] if child_start is None else is_real_position[:, 1:] * child_start[:, 1:]
            bos_per_position = (bos_probs[:,1:] * counted).sum() / counted.sum()
        
        all_p_exist_weight = all_p_exist_share * all_sentence_is_real
        # num_main_total = total_num_sentences
        # num_alt_total = 0

        
        return (
            all_sentence_vectors,
            all_sentence_bos_probs,
            all_sentence_is_real,
            all_p_exist_weight,
            bos_per_position,
            num_sentences_per_doc,
            all_tokens_out,
            original_position,
            patch_loss,
            short_sentence_loss,
            all_bos_starts,
            all_owned_end,
        )

