import contextlib
import os
import torch
import torch.nn as nn
from configs.default_config import Config
from models.transformer import TransformerDecoder,TransformerEncoder,AutoregressiveDecoder,ff_ratio
import models.transformer as _transformer
from typing import Tuple, Optional
import math
import torch.nn.functional as F
from losses.reconstruction import calculate_reconstruction_loss,calculate_token_loss,gathered_dot,_regression_blend
from models.edit_negatives import make_edit_negatives, build_edit_source, local_edit_codes
from utils.helper_functions import calculate_mean_similarity,expected_l2_norm,calculate_spherical_uniformity_loss,compute_improved_coverage_loss,arc_cosine_similarity_seq,compute_isotropy_loss
from splitter.segment_splitter import SegmentSplitter, child_tokens
from splitter.stitcher import Stitcher
from utils.content_id import span_content_id, slot_source_ids
from torch.distributions import Beta


bce = F.binary_cross_entropy

# Decoder/denoiser prompt is [time, self-condition, code x CV]: 2 tokens precede the CV code tokens.
PROMPT_EXTRA_TOKENS = 2


def _mark_batch_dynamic(*tensors):
    """Inputs of the compiled transformer stacks (PlZonkey, COMPILE_TRANSFORMER_STACKS) get a
    dynamic batch dim from the first call. The stacks also run inside the checkpointed passes:
    if the first compiled graph were specialized to one batch size, the next new size (e.g. the
    interface's 128 samples) would add a general graph that dynamo tries first, and a pass
    recomputed in backward would run a different graph than in its forward (CheckpointError:
    different number of saved tensors). No-op inside compiled code and for batch <= 1."""
    if torch.compiler.is_compiling():
        return
    for t in tensors:
        if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] > 1:
            torch._dynamo.maybe_mark_dynamic(t, 0)


@torch._dynamo.disable(recursive=False)
def _run_compiled_stack(stack, dynamic_tensors: tuple, *args, **kwargs):
    """Call a stack compiled in place (PlZonkey, COMPILE_TRANSFORMER_STACKS) through its own
    compiled entry instead of inlining a fresh copy into every outer dynamo resume frame, and
    mark its batch-sized inputs dynamic before entering dynamo so step 0 compiles dynamic s0."""
    _mark_batch_dynamic(*dynamic_tensors)
    return stack(*args, **kwargs)


def _level_value(name: str, level: int, default=0.0):
    """Entry `level` of a per-level Config list, or `default` when unset."""
    values = getattr(Config, name, None)
    if values is None or level < 0 or level >= len(values) or values[level] is None:
        return default
    return values[level]


def _aux_decode_on() -> bool:
    """The auxiliary decoder rows (Config.AUX_DECODE_SHARE) are on at some level."""
    share = getattr(Config, "AUX_DECODE_SHARE", None)
    if share is None:
        return False
    values = share if isinstance(share, (list, tuple)) else [share]
    return any(v is not None and float(v) > 0 for v in values)


def draw_mlm_negatives(sample_probs, positive_ix, num_negatives, content=None, rounds=64):
    """The MLM's random negatives: num_negatives document positions per positive, drawn from
    sample_probs [positions], none at the positive's own position and, given content [positions]
    (an id per position, < 0 = none), none holding the positive's content: at level 0 every
    position of the same character holds the very same vector, so it would be the positive itself
    (a space, about one character in six, drew some 16 copies of the target among 100 negatives).
    Colliding draws are redrawn, at most `rounds` times. Returns (sampled [n, num_negatives], left
    [n, num_negatives]: draws still colliding, for the caller to mask)."""
    n = positive_ix.shape[0]
    sampled = torch.multinomial(sample_probs, n * num_negatives, replacement=True).reshape(n, num_negatives)
    target = None if content is None else content[positive_ix].unsqueeze(1)

    def collisions(s):
        c = s == positive_ix.unsqueeze(1)
        if target is not None:
            c = c | ((target >= 0) & (content[s] == target))
        return c

    collision = collisions(sampled)
    for _ in range(rounds):
        if not bool(collision.any()):
            break
        sampled[collision] = torch.multinomial(sample_probs, int(collision.sum().item()), replacement=True)
        collision = collisions(sampled)
    return sampled, collision


@contextlib.contextmanager
def _frozen_parameters(module: nn.Module):
    """Temporarily stop gradients into `module`'s parameters (not into its inputs)."""
    params = [p for p in module.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    _transformer._LAYER_CHECKPOINT_OFF[0] += 1    # no per-layer recompute of a frozen call
    try:
        yield
    finally:
        _transformer._LAYER_CHECKPOINT_OFF[0] -= 1
        for p in params:
            p.requires_grad_(True)


class _FrozenCompressFn(torch.autograd.Function):
    """Differentiate layer.compress(denoised, existence) into (denoised, existence) only without
    mutating parameter requires_grad or _LAYER_CHECKPOINT_OFF (which breaks compiled stack
    checkpointing) and without saving compress()'s intermediate activations during forward."""

    @staticmethod
    def forward(ctx, denoised: torch.Tensor, existence: torch.Tensor, layer: "ZonkeyLayer"):
        ctx.layer = layer
        ctx.cpu_rng = torch.get_rng_state()
        ctx.cuda_rng = torch.cuda.get_rng_state(denoised.device) if denoised.is_cuda else None
        ctx.save_for_backward(denoised.detach(), existence.detach())
        with torch.no_grad():
            return layer.compress(denoised.detach(), existence.detach())

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        denoised, existence = ctx.saved_tensors
        need_den = bool(ctx.needs_input_grad[0])
        need_ex = bool(ctx.needs_input_grad[1])
        if not (need_den or need_ex):
            return None, None, None
        devices = [denoised.device] if denoised.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            torch.set_rng_state(ctx.cpu_rng)
            if ctx.cuda_rng is not None:
                torch.cuda.set_rng_state(ctx.cuda_rng, denoised.device)
            den_leaf = denoised.detach().requires_grad_(need_den)
            ex_leaf = existence.detach().requires_grad_(need_ex)
            est = ctx.layer._compress_for_input_grad(den_leaf, ex_leaf)
            inputs = []
            if need_den:
                inputs.append(den_leaf)
            if need_ex:
                inputs.append(ex_leaf)
            grads = list(torch.autograd.grad(est, inputs, grad_outputs=grad_output, allow_unused=True))
        g_den = grads.pop(0) if need_den else None
        g_ex = grads.pop(0) if need_ex else None
        return g_den, g_ex, None


class ResidualConv1d(nn.Module):
    def __init__(self, d_model, kernel_size=3, left_only=False):
        super().__init__()
        # left_only (Config.COMPRESSOR_CONV_LEFT_ONLY): position i reads positions i-2, i-1, i,
        # never i+1. The centred kernel mixes the first position behind a unit into its last
        # position at full weight, whatever its existence (at levels >= 1 that is the whole next
        # child). Same weights and shapes either way.
        self.left_only = bool(left_only)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                              padding=0 if self.left_only else kernel_size//2)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, L, D)
        residual = x
        x = x.transpose(1, 2)
        if self.left_only:
            x = F.pad(x, (self.kernel_size - 1, 0))
        x = self.conv(x)
        x = x.transpose(1, 2)
        x = self.activation(x)
        x = self.norm(x)
        return x + residual


class TimeEmbedding(nn.Module):
    """Sinusoidal time/flow-position embedding + MLP.

    Flow matching samples the flow time t densely over [0, 1], so the
    conditioning signal must vary smoothly and expressively across the whole
    continuum. The old 2-vector lerp could only represent a 1-D family of
    conditioning vectors; this gives the network a proper time embedding.
    """
    def __init__(self, d_model: int, max_period: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        t = t.view(-1).float()
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        args = t[:, None] * freqs[None] * 1000.0  # spread t over the embedding's useful range
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.mlp(emb)

class ZonkeyLayer(nn.Module):
    def __init__(self, level: int, previous_layer: Optional[nn.Module] = None):
        super().__init__()
        self.level = level
        self.previous_layer = previous_layer
        d_model = Config.D_MODEL[level]
        self.max_seq_len = Config.MAX_SEQ_LENGTHS[level]
        # Tokens per child (splitter.child_tokens): 1 when this level widens by the child's CV,
        # CV when it keeps the child's width (the child's code vectors are read as its tokens).
        self.k = child_tokens(level)
        # A child's tokens keep their relative norms (they are slices of one code): sequences are
        # normalized per child, to the norm of a whole child code, not per token.
        self.child_norm = expected_l2_norm(self.k * d_model)
        self.d_model = d_model
        self.upwards_d_model = d_model*Config.COMPRESSION_VECTORS[level]
        self.upwards_norm = expected_l2_norm(self.upwards_d_model)
        self.dim_norm = expected_l2_norm(d_model)

        # EoS prediction components
        self.eos_vector = nn.Parameter(torch.randn(d_model),requires_grad=True)
        self.eos_weight = nn.Parameter(torch.ones(1),requires_grad=True)
        self.bos_scaling = math.sqrt(d_model)
        self.eos_bias_per_position = nn.Parameter(torch.zeros(1,self.max_seq_len+Config.COMPRESSION_VECTORS[level]+1),requires_grad=True)
        self.eos_overall_bias = nn.Parameter(torch.zeros(1),requires_grad=True)
        self.eos_target_bias = Config.EOS_TARGET_BIAS[level] #so the regularization pushes us to this instead of 0
        self.eos_temprature = nn.Parameter(torch.zeros(1),requires_grad=True)

        self.bos_layer = nn.Linear(self.d_model, 1)
        self.signal_coherence = nn.Linear(self.upwards_d_model, 1)

        self.mask_vector = nn.Parameter(torch.randn(d_model),requires_grad=True)
        self.classification_head = nn.Linear(d_model, 3)


        
        
        # compressor
        self.compressor = TransformerEncoder(
            d_model = Config.D_MODEL[level],
            n_heads = Config.NUM_HEADS[level],
            d_ff = int(Config.D_MODEL[level]*ff_ratio(level)),
            max_seq_len = Config.MAX_SEQ_LENGTHS[level]+Config.COMPRESSION_VECTORS[level]+1, 
            dropout = Config.DROPOUT,
            num_layers = Config.NUM_UPWARD_LAYERS[level]
            )
        self.compressor_cls_emd = nn.Parameter(torch.randn(1,Config.COMPRESSION_VECTORS[level],d_model,device=Config.DEVICE),requires_grad=True)
        self.compressor_cls_existence_probs = nn.Parameter(torch.ones(1,Config.COMPRESSION_VECTORS[level],device=Config.DEVICE),requires_grad=False)

        # Config.COMPRESSOR_CONV False: no convolution in front of the Compressor's stack (None).
        # Config.COMPRESSOR_CONV_LEFT_ONLY: see ResidualConv1d.
        self.local_feature_extractor = (ResidualConv1d(
            d_model, kernel_size=3, left_only=bool(getattr(Config, "COMPRESSOR_CONV_LEFT_ONLY", False)))
            if bool(getattr(Config, "COMPRESSOR_CONV", True)) else None)

        self.segment_splitter = SegmentSplitter(
            level=level,
            max_num_sentences=Config.MAX_SEQUENCES_PER_BATCH[level])
        # Without the stitcher (Config.STITCHER False) windows are assembled by concatenation.
        self.stitcher = (Stitcher(level=level, token_embedding_layer=self.previous_layer, child_tokens=self.k)
                         if getattr(Config, "STITCHER", True) else None)


        # Flow-time conditioning embedding (replaces the old 2-vector lerp).
        self.time_embedding = TimeEmbedding(d_model)

        # Self-conditioning: the model's previous x1 estimate (compressed space,
        # flattened) is projected to ONE extra prompt token. When no estimate exists
        # (clean/FM passes, first sampler step) the learned null token is used, so the
        # architecture is identical with or without an estimate.
        self.self_cond_proj = nn.Linear(self.upwards_d_model, d_model)
        self.null_self_cond = nn.Parameter(torch.zeros(d_model), requires_grad=True)
        


        # Prompt [time, self_cond, compressed x CV]: always-real positions ahead of the sequence,
        # the same length for decoding and for MLM-style inputs (_mlm_denoiser_prefix).
        self.prompt_len = Config.COMPRESSION_VECTORS[level] + PROMPT_EXTRA_TOKENS
        self.ones = torch.ones(1, self.prompt_len, device=Config.DEVICE)
        # AR pass (Config.AR_WEIGHT, levels >= 1): the denoiser also reads a document's whole
        # sequence of child codes left to right, so its position table covers that length.
        self.ar_weight = float(_level_value("AR_WEIGHT", level, 0.0) or 0.0) if level > 0 else 0.0
        denoiser_len = self.max_seq_len
        if self.ar_weight > 0:
            denoiser_len = max(denoiser_len, int(Config.MAX_DOC_LENGTHS[level]))
        # "This code was predicted by the AR pass of the level above": stands in the time slot
        # when this level decodes such a code (AR_RECONSTRUCTION_WEIGHT of the level above).
        # Built only then, so every other configuration keeps its parameter list.
        upper_ar = (level + 1 < Config.AGENT_LEVELS
                    and float(_level_value("AR_WEIGHT", level + 1, 0.0) or 0.0) > 0
                    and float(_level_value("AR_RECONSTRUCTION_WEIGHT", level + 1, 0.0) or 0.0) > 0)
        self.ar_time_token = nn.Parameter(torch.zeros(d_model), requires_grad=True) if upper_ar else None
        # AR_DECODE_PASSES of the level above (> 1): one more such vector for every further pass
        # (ar_decode_passes). They start at zero: a later pass starts as the ordinary decode at
        # t=0 of the code of the pass before it, self-conditioned on that code.
        upper_passes = max(1, int(_level_value("AR_DECODE_PASSES", level + 1, 1) or 1)) if upper_ar else 1
        self.ar_extra_time_tokens = (nn.ParameterList([nn.Parameter(torch.zeros(d_model), requires_grad=True)
                                                       for _ in range(upper_passes - 1)])
                                     if upper_passes > 1 else None)
        self.denoiser = TransformerEncoder(
            d_model = Config.D_MODEL[level],
            n_heads = Config.NUM_HEADS[level],
            d_ff = int(Config.D_MODEL[level]*ff_ratio(level)),
            max_seq_len = denoiser_len + self.prompt_len,
            dropout = Config.DROPOUT,
            num_layers = Config.NUM_DENOISER_LAYERS[level]
            )
        self.alpha = torch.tensor(1.0,device=Config.DEVICE,requires_grad=False)
        self.beta = torch.tensor(3.0,device=Config.DEVICE,requires_grad=False)
        self.beta_dist_mean = self.alpha / (self.alpha + self.beta)
        self.beta_dist = Beta(self.alpha, self.beta)
        self.noise_step_size = torch.tensor(Config.NOISE_STEP_SIZE[self.level],device=Config.DEVICE,requires_grad=False)
        self.noise_last_step_size = torch.tensor(Config.NOISE_LAST_STEP_SIZE[self.level],device=Config.DEVICE,requires_grad=False) 
        # Config.DECOMPRESSOR_ENCODER: the Decompressor is an encoder stack like the Compressor
        # and the Denoiser (same layer, same attention). It reads [prompt; learned queries] with
        # the prompt walled off (isolated_prefix): every query reads the prompt and every other
        # query, nothing reaches the prompt. Off: the causal decoder layer of the runs so far.
        self.decompressor_encoder = bool(getattr(Config, "DECOMPRESSOR_ENCODER", False))
        if self.decompressor_encoder:
            if not getattr(Config, "PARALLEL_DRAFT", False):
                raise ValueError("DECOMPRESSOR_ENCODER needs PARALLEL_DRAFT (the encoder has no self-feeding unroll)")
            self.decompressor = TransformerEncoder(
                d_model = Config.D_MODEL[level],
                n_heads = Config.NUM_HEADS[level],
                d_ff = int(Config.D_MODEL[level]*ff_ratio(level)),
                max_seq_len = self.max_seq_len + self.prompt_len,
                dropout = Config.DROPOUT,
                num_layers = Config.NUM_DECOMPRESSOR_LAYERS[level]
                )
        else:
            self.decompressor = TransformerDecoder(
                d_model = Config.D_MODEL[level],
                n_heads = Config.NUM_HEADS[level],
                d_ff = int(Config.D_MODEL[level]*ff_ratio(level)),
                max_seq_len = self.max_seq_len + self.prompt_len,
                dropout = Config.DROPOUT,
                use_rezero = False,
                decoder = True,
                init_scale = 0.5,
                num_layers = Config.NUM_DECOMPRESSOR_LAYERS[level]
                )
        # Config.EXISTENCE_PER_LAYER: in the decode pass the existence the Denoiser attends with
        # is read again after every layer (_existence_after_layer); the estimates between the
        # layers carry the existence loss at EXISTS_LAYER_WEIGHT times EXISTS_WEIGHT.
        self.existence_per_layer = bool(getattr(Config, "EXISTENCE_PER_LAYER", False))
        self.exists_layer_weight = float(_level_value("EXISTS_LAYER_WEIGHT", level, 1.0))
        self.ar_decoder = AutoregressiveDecoder(decompressor=self.decompressor, denoiser=self.denoiser) #no new weights here
        self._set_existence_rule()
        # Learned inputs of the parallel draft (Config.PARALLEL_DRAFT): one per output
        # position, at the scale of every other sequence vector (norm ~ dim_norm).
        self.draft_queries = nn.Parameter(torch.randn(1, self.max_seq_len, d_model), requires_grad=True)
        # Set by PlZonkey on the steps where the no-grad diagnostics should be logged.
        self.diagnostics_this_step = False
        # A frozen level only encodes (no losses, no gradient); see forward.
        self.frozen = False
        self.limit_gradients = False  # PlZonkey sets this before EXTENDED_GRADIENTS_FROM_STEP
        # The auxiliary decoder rows (Config.AUX_DECODE_SHARE): this forward's windows as a place to
        # make local edits (_build_edit_bank), and what their random stream is keyed by: the step
        # and the microbatch inside it (PlZonkey.training_step sets both before every forward; a
        # forward whose caller sets none, a test or the calibration, draws from one fixed stream).
        self._edit_source = None
        self.aux_step = None
        self.aux_micro = 0
        # Set around a forward nothing is learnt from (the sample prints): no rows, no work, no draws.
        self.aux_rows_off = False



        if self.level != Config.AGENT_LEVELS - 1:
            self.coherence_generator = nn.Sequential(
                nn.Linear(self.upwards_d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.upwards_d_model)
            )    
        
        # Drifting loss queue: FIFO of detached clean_compressed vectors from recent batches
        # persistent=False -> excluded from state_dict, no checkpoint mismatch
        queue_size = Config.DRIFTING_QUEUE_SIZE[level]
        flat_dim = Config.COMPRESSION_VECTORS[level] * d_model
        self.register_buffer('_drifting_queue', torch.zeros(queue_size, flat_dim), persistent=False)
        # Content id of each queued code (-1 = empty), written at the same ring indices.
        self.register_buffer('_drifting_queue_ids', torch.full((queue_size,), -1, dtype=torch.long), persistent=False)
        self._drifting_queue_ptr = 0
        self._drifting_queue_count = 0
        self._pending_clean_for_queue = None
        self._pending_ids_for_queue = None
        # Set by Zonkey.forward before the level loop: the batch's prefix hashes and the
        # power table used to compute window content ids (utils/content_id.py).
        self._batch_prefix_hash = None
        self._pow_table = None
        # This level's input codes (normalized) and their ids from the last forward; the
        # level above uses them as its vocabulary of real codes (interface loss, C4c).
        self._last_doc_codes = None
        self._last_doc_ids = None
        # Bound once so dynamo never sees a fresh method object id (and cache-line invalidation on
        # GC) on every compressed_to_denoised call.
        self._existence_fn = self._existence_after_layer

        checkpoint_scope = getattr(Config, "GRADIENT_CHECKPOINT_SCOPE", "all")
        if Config.USE_GRADIENT_CHECKPOINTING and checkpoint_scope in ("all", "passes"):
            def _checkpointed_pass(*args, **kwargs):
                return torch.utils.checkpoint.checkpoint(
                    self._denoise_and_reconstruct, *args, **kwargs, use_reentrant=False
                )
            # Without the level-wide checkpoint around it, torch.compile cannot trace this
            # activation checkpoint (dynamo AssertionError in lift_tracked_freevar_to_input),
            # so in "passes" scope the checkpointed pass runs outside dynamo.
            self.denoise_and_reconstruct = (torch._dynamo.disable(_checkpointed_pass)
                                            if checkpoint_scope == "passes" else _checkpointed_pass)
        else:
            self.denoise_and_reconstruct = self._denoise_and_reconstruct
    
    def as_children(self, x: torch.Tensor) -> torch.Tensor:
        """[..., T, d] token sequence -> [..., T // k, k * d] child vectors (identity at k = 1)."""
        if self.k == 1:
            return x
        return x.reshape(*x.shape[:-2], x.shape[-2] // self.k, self.k * x.shape[-1])

    def _parent_time_token(self) -> Optional[torch.Tensor]:
        ref = getattr(self, "_own_parent_time_token_ref", None)
        return ref[0] if ref else None

    def norm_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a token sequence per child (per token at k = 1) to the child-code norm."""
        if self.k == 1:
            return F.normalize(x, p=2, dim=-1) * self.dim_norm
        return (F.normalize(self.as_children(x), p=2, dim=-1) * self.child_norm).reshape(x.shape)

    @torch.no_grad()
    def push_clean_to_queue(self):
        """Ring-buffer push of the last batch's clean compressed vectors into the
        coverage memory queue. Called AFTER backward (from training_step) so it never
        mutates queue state inside the gradient-checkpointed forward/recompute."""
        pend = getattr(self, "_pending_clean_for_queue", None)
        if pend is None:
            return
        q = self._drifting_queue
        flat = F.normalize(pend.reshape(pend.shape[0], -1), p=2, dim=-1).to(q.dtype)
        n = min(flat.shape[0], q.shape[0])
        idx = (torch.arange(n, device=q.device) + self._drifting_queue_ptr) % q.shape[0]
        q[idx] = flat[:n]
        pend_ids = getattr(self, "_pending_ids_for_queue", None)
        if pend_ids is not None and pend_ids.shape[0] == pend.shape[0]:
            self._drifting_queue_ids[idx] = pend_ids[:n].to(self._drifting_queue_ids.dtype)
        else:
            self._drifting_queue_ids[idx] = -1
        self._drifting_queue_ptr = int((self._drifting_queue_ptr + n) % q.shape[0])
        self._drifting_queue_count = int(min(self._drifting_queue_count + n, q.shape[0]))
        self._pending_clean_for_queue = None
        self._pending_ids_for_queue = None

    def noise_schedule(self, t: torch.Tensor) -> torch.Tensor:
        return t
    
    # def add_noise(self, x: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
    #     """
    #     noise_level means "1 - expected cosine similarity".
    #     So noise_level=0.1 → expected cosine ≈ 0.9
    #     noise_level=0.04 → expected cosine ≈ 0.96
        
    #     Internally converts to signal_strength = (1 - noise_level)^2
    #     to achieve approximately the desired expected cosine after renormalization.
    #     """
    #     # Clamp noise_level to valid range [0, 1]
    #     nl = noise_level.clamp_(0.0, 1.0 - 1e-6)
        
    #     # Desired expected cosine similarity
    #     target_cosine = 1.0 - nl
        
    #     # Convert to signal & noise strengths (variance-preserving)
    #     # signal_strength = target_cosine ** 2   → gives E[cos] ≈ target_cosine
    #     signal_strength = target_cosine * target_cosine
    #     noise_strength = 1.0 - signal_strength

    #     # Generate isotropic Gaussian noise
    #     noise = torch.randn_like(x)

    #     # Forward diffusion step
    #     noisy = (
    #         torch.sqrt(signal_strength).view(-1, 1, 1) * x +
    #         torch.sqrt(noise_strength).view(-1, 1, 1) * noise
    #     )

    #     # Renormalize to your fixed expected norm
    #     batch_size = noisy.shape[0]
    #     noisy_flat = noisy.view(batch_size, -1)
    #     noisy_flat = F.normalize(noisy_flat, p=2, dim=-1) * self.upwards_norm

    #     return noisy_flat.view_as(noisy)
    
    @staticmethod
    def _slerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between unit vectors a and b.

        a, b: (B, D) unit vectors. t: (B,) or scalar in [0, 1].
        Returns unit vectors: t=0 -> a, t=1 -> b. Falls back to (renormalized)
        linear interp when a and b are nearly colinear (sin(omega) ~ 0).
        """
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=a.device, dtype=a.dtype)
        t = t.reshape(-1, 1).to(a.dtype)
        dot = (a * b).sum(-1, keepdim=True).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        omega = torch.acos(dot)
        sin_omega = torch.sin(omega)
        small = sin_omega.abs() < 1e-4
        coef_a = torch.sin((1.0 - t) * omega) / sin_omega
        coef_b = torch.sin(t * omega) / sin_omega
        out = coef_a * a + coef_b * b
        lerp = (1.0 - t) * a + t * b
        out = torch.where(small, lerp, out)
        return F.normalize(out, p=2, dim=-1)

    @staticmethod
    def _sphere_log_map(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Tangent at unit-vector x pointing to unit-vector y."""
        output_dtype = x.dtype
        x = x.float()
        y = y.float()
        dot = (x * y).sum(-1, keepdim=True).clamp(-1.0, 1.0)
        theta = torch.acos(dot.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        tangent = y - dot * x
        tangent_norm = tangent.norm(dim=-1, keepdim=True)
        scaled = tangent * (theta / tangent_norm.clamp_min(1e-7))
        return torch.where(tangent_norm < 1e-6, tangent, scaled).to(output_dtype)

    @staticmethod
    def _sphere_exp_map(x: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        """Move from unit-vector x by a tangent vector on the unit sphere."""
        output_dtype = x.dtype
        x = x.float()
        tangent = tangent.float()
        distance = tangent.norm(dim=-1, keepdim=True)
        direction = tangent / distance.clamp_min(1e-7)
        moved = torch.cos(distance) * x + torch.sin(distance) * direction
        result = F.normalize(torch.where(distance < 1e-7, x, moved), p=2, dim=-1)
        return result.to(output_dtype)

    def flow_interpolate(self, x: torch.Tensor, noise_level: torch.Tensor,
                         noise: Optional[torch.Tensor] = None):
        """Flow-matching interpolation along the geodesic from data (noise_level=0)
        toward a random noise sample (noise_level=1), on the sphere of radius
        ``upwards_norm``. Returns (x_t, noise) so callers can reuse the noise sample.
        """
        batch = x.shape[0]
        x_flat = x.reshape(batch, -1)
        x_unit = F.normalize(x_flat, p=2, dim=-1)
        if noise is None:
            noise = torch.randn_like(x_flat)
        noise_unit = F.normalize(noise.reshape(batch, -1), p=2, dim=-1)
        nl = torch.clamp(noise_level, min=0.0, max=1.0) if torch.is_tensor(noise_level) else noise_level
        x_t = self._slerp(x_unit, noise_unit, nl) * self.upwards_norm
        return x_t.view_as(x), (noise_unit * self.upwards_norm).view_as(x)

    def u_to_t(self, u: torch.Tensor) -> torch.Tensor:
        """Schedule position u in [0, 1] -> this level's flow time t.

        The schedule is fixed in effective SNR rho = sqrt(D) * cot(t * pi / 2) (D = this
        level's code dimension): u maps to rho = NOISE_SNR_MID * cot(u * pi / 2), the same rho
        at every level and width. The slerp path stays identifiable until roughly
        (1 - t) ~ 1/sqrt(D), so without this a wider level spends more of the schedule on
        noise where the answer is already decided. Identity at D = NOISE_SNR_MID**2.
        Float64 inside: in float32 pi/2 rounds up and its cosine comes out negative."""
        D = float(self.upwards_d_model)
        x = u.double().clamp(0, 1) * (math.pi / 2)
        cot_u = (torch.cos(x) / torch.sin(x).clamp_min(1e-300)).clamp_min(0.0)
        rho = Config.NOISE_SNR_MID * cot_u
        t = (2 / math.pi) * torch.atan2(torch.ones_like(rho), rho / math.sqrt(D))
        return t.clamp(0, 1).to(u.dtype)

    def t_to_u(self, t: torch.Tensor) -> torch.Tensor:
        """Inverse of u_to_t."""
        D = float(self.upwards_d_model)
        x = t.double().clamp(0, 1) * (math.pi / 2)
        cot_t = (torch.cos(x) / torch.sin(x).clamp_min(1e-300)).clamp_min(0.0)
        u = (2 / math.pi) * torch.atan2(torch.ones_like(cot_t), math.sqrt(D) * cot_t / Config.NOISE_SNR_MID)
        return u.clamp(0, 1).to(t.dtype)

    def add_noise(self, x: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
        """Interpolate x toward a fresh random noise sample by ``noise_level`` along
        the geodesic (noise_level=0 -> x, noise_level=1 -> noise). Stays on the sphere."""
        return self.flow_interpolate(x, noise_level)[0]
    
    def ar_decode_passes(self, code: torch.Tensor, passes: Optional[int] = None, through_estimate: bool = True,
                         handed: Optional[list] = None, return_estimates: bool = False):
        """Decode a code predicted by the level above's AR pass, as training and ar_generate both
        do it. Pass 1: the predicted code in the code slot, the empty self-condition, ar_time_token
        on the time embedding at t=0 (the one pass every AR run so far used). Each further pass
        (AR_DECODE_PASSES of the level above): the code of the pass before it, i.e. the compress
        of its decode, in the code slot AND as the self-condition, with that pass's own vector on
        the time embedding. No noise: the result is a function of the predicted code.

        Returns [(sequence, existence)] per pass. through_estimate False: the code handed from a
        pass to the next carries no gradient (each pass is trained on its own input, as the DDMM
        pass is trained on its no-grad estimate). handed: the codes for passes 2.. when the caller
        already has them (the same decode run a second time for another gradient route: its
        compress would repeat the first run's to the bit). return_estimates: also return them."""
        tokens = [self.ar_time_token] + (list(self.ar_extra_time_tokens) if self.ar_extra_time_tokens is not None else [])
        if passes is not None:
            tokens = tokens[:max(1, int(passes))]
        t0 = torch.zeros(code.shape[0], device=code.device, dtype=code.dtype)
        outs, estimates, x, sc = [], [], code, None
        for i, token in enumerate(tokens):
            sequence, real = self.compressed_to_denoised(x, t0, self_cond=sc, time_token=token)
            outs.append((sequence, real))
            if i + 1 < len(tokens):
                if handed is not None:
                    x = handed[i]
                elif through_estimate:
                    x = self.compress(sequence, real)
                else:
                    with torch.no_grad():
                        x = self.compress(sequence, real)
                estimates.append(x)
                sc = x
        return (outs, estimates) if return_estimates else outs

    def _set_existence_rule(self):
        """Config.PROBABILISTIC_ATTENTION on this level's three stacks that attend with a soft
        existence: the Compressor (the Splitter's existence over a window), the Decompressor and
        the Denoiser (the decoding module's own estimate). The Splitter's stack only ever sees
        existences of 0 and 1, where the two rules give the same weights."""
        rule = str(getattr(Config, "PROBABILISTIC_ATTENTION", "bias") or "bias")
        assert rule in ("bias", "expectation"), f"PROBABILISTIC_ATTENTION {rule!r}: expected 'bias' or 'expectation'"
        self.existence_rule = rule
        for stack in (self.compressor, self.decompressor, self.denoiser):
            found = 0
            for module in stack.modules():
                if isinstance(module, _transformer.ProbabilisticAttention):
                    module.existence_rule = rule
                    found += 1
            assert found > 0 or stack is self.decompressor, "PROBABILISTIC_ATTENTION: a stack without a ProbabilisticAttention layer"

    def _compress_for_input_grad(self, x, existence_probs):
        # This graph only lives until the immediately following autograd.grad.
        # Keep the regular compressor and the no-grad estimate forward unchanged.
        if Config.CHECKPOINT_TRANSIENT_COMPRESSOR:
            return self.compress(x, existence_probs)
        return self.compress(x, existence_probs, checkpoint_layers=False)

    def compress(self, x: torch.Tensor, existence_probs: torch.Tensor, *, checkpoint_layers=True) -> torch.Tensor:
        x0 = x
        if self.local_feature_extractor is not None:
            x0 = self.local_feature_extractor(x0)

        x0 = torch.cat([self.compressor_cls_emd.expand(x0.shape[0], -1, -1), x0], dim=1)
        existence_probs = torch.cat([self.compressor_cls_existence_probs.expand(x0.shape[0], -1), existence_probs], dim=1)

        x = _run_compiled_stack(self.compressor, (x0, existence_probs), x0, existence_probs,
                                checkpoint_layers=checkpoint_layers)

        compressed = x[:, :Config.COMPRESSION_VECTORS[self.level]]
        batch_size = compressed.shape[0]
        compressed_flat = compressed.view(batch_size, -1)

        cls_flat = self.compressor_cls_emd.view(1, -1)
        compressed_flat = compressed_flat - cls_flat * (1 - Config.EPS)
        compressed_flat = F.normalize(compressed_flat, p=2, dim=-1) * self.upwards_norm

        return compressed_flat.view(batch_size, Config.COMPRESSION_VECTORS[self.level], -1)

    def _recompress_dirty_estimate(self, denoised, existence):
        return _FrozenCompressFn.apply(denoised, existence, self)

    @torch._dynamo.disable(recursive=False)
    def _dirty_estimate(self, clean_compressed, t_mid):
        """The first denoising pass and its feedback to the second pass."""
        through = torch.is_grad_enabled() and Config.DIRTY_BACKPROP_THROUGH_ESTIMATE and not self.limit_gradients
        with torch.set_grad_enabled(through):
            mid, _, real = self.denoise_and_reconstruct(clean_compressed.detach(), noise_level=t_mid)
            if not through:
                estimate = self.compress(mid, real)
            else:
                estimate = self._recompress_dirty_estimate(mid, real)
        # The path loss uses mid as a reference. Only estimate carries feedback.
        return mid.detach(), estimate

    def compute_bos_probability_splitter(self, vectors: torch.Tensor) -> torch.Tensor:
        #this uses the splitter's bos classifier, we don't actually have to do so and I'm not sure if this using it is good.
        #in fact why would we even use the same bos classifier for decompressed and denoised
        return self.segment_splitter.bos_classifier(vectors)

    
    
    def compute_bos_probability(self, vectors: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(torch.clamp(self.bos_layer(vectors).squeeze(-1)/self.bos_scaling+Config.EOS_TARGET_BIAS[self.level],min=-13.8155,max=13.8155))
        top = getattr(Config, "MAX_BOS_PROB", None)
        if top is not None:
            # The Splitter's cap (segment_splitter.LinearEncoder): the estimate can fall behind a
            # boundary only as far as the label it is trained on.
            probs = probs * float(top)
        if self.k > 1:
            # Only child starts can end a window (as in the splitter): existence is constant
            # over a child's tokens.
            start = (torch.arange(probs.shape[-1], device=probs.device) % self.k == 0)
            probs = torch.where(start, probs, torch.full_like(probs, Config.EPS))
        return probs
    
    def compute_bos_probability_logits(self, vectors: torch.Tensor) -> torch.Tensor:
        return self.bos_layer(vectors).squeeze(-1)+Config.EOS_TARGET_BIAS[self.level]
    
    # Outside the compiled stacks (COMPILE_TRANSFORMER_STACKS): traced into the Denoiser's graph, the
    # backward of these reads (one cumulative product per layer) was fused into a single GPU kernel
    # of 6.9 MB that the assembler did not finish in 40 minutes (2026-12-01). Run eagerly they are the
    # same few small operations as the draft's and the final read, which were never compiled.
    @torch._dynamo.disable
    def _existence_after_layer(self, x: torch.Tensor, draft: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Config.EXISTENCE_PER_LAYER: the existence the next Denoiser layer attends with, read
        from this layer's output x [B, prompt + L, D] the way the final estimate is read from the
        last layer's: the stack's final norm, the per-child norm, plus the draft where
        BOUNDARY_HEAD_READS_DRAFT, through the same head. Returns [B, L]. float32 whatever
        precision the stack runs in (the cumulative product needs it)."""
        ctx = torch.autocast("cuda", enabled=False) if x.is_cuda else contextlib.nullcontext()
        with ctx:
            seq = self.norm_tokens(self.denoiser.last_layer_norm(x[:, self.prompt_len:, :].float()))
            head_in = seq if draft is None else seq + draft.float()
            return self.bos_probs_to_inferred_real_position(self.compute_bos_probability(head_in))

    def compressed_to_denoised(self, compressed: torch.Tensor, noise_level: torch.Tensor,
                               self_cond: Optional[torch.Tensor] = None,
                               self_cond_keep: Optional[torch.Tensor] = None,
                               time_token: Optional[torch.Tensor] = None,
                               return_layer_existence: bool = False) -> torch.Tensor:
        # return_layer_existence (Config.EXISTENCE_PER_LAYER): a third value, the existence
        # estimates the Denoiser's layers attended with, [B, L] each: the draft's first, then the
        # one read after every layer but the last (the last layer's is the returned estimate).
        batch_size = compressed.shape[0]
        # Explicit flow-time conditioning (no cosine inference; t is always known under FM).
        if not torch.is_tensor(noise_level):
            noise_level = torch.full((batch_size,), float(noise_level), device=compressed.device, dtype=compressed.dtype)
        elif noise_level.dim() == 0:
            noise_level = noise_level.expand(batch_size)
        time_vec = self.time_embedding(noise_level).to(compressed.dtype)
        if time_token is not None:
            # A learned offset on the time embedding (self.ar_time_token): the code is not a point
            # on the noise path but a prediction of the level above's AR pass. The vector starts
            # at zero, so the decode starts as the ordinary one for this noise level (callers pass
            # t=0) and learns what "this comes from AR" should change. The embedding is detached:
            # this path teaches the offset, not the shared time embedding.
            time_vec = time_vec.detach() + time_token.to(compressed.dtype).view(1, -1)

        # Self-conditioning token: the model's previous x1 estimate (flattened compressed
        # space) projected to one prompt token; learned null token when no estimate exists.
        null_tok = self.null_self_cond.unsqueeze(0).expand(batch_size, -1)
        if self_cond is not None:
            sc_tok = self.self_cond_proj(self_cond.reshape(batch_size, -1).to(compressed.dtype))
            if self_cond_keep is not None:      # per sample: estimate, or the null token
                sc_tok = torch.where(self_cond_keep.view(-1, 1), sc_tok, null_tok.to(sc_tok.dtype))
        else:
            sc_tok = null_tok

        prompt = torch.cat([
            time_vec.view(batch_size, 1, compressed.shape[2]),
            sc_tok.view(batch_size, 1, compressed.shape[2]),
            compressed
        ], dim=1)

        prompt_len = prompt.shape[1]
        if getattr(Config, "PARALLEL_DRAFT", False):
            # One causal pass over [prompt; learned queries]. Each draft position reads the
            # code through attention; nothing is fed back, so the draft cannot accumulate
            # (the 27-step unroll summed every earlier increment into each position and its
            # norm grew with position, 9.5k -> 22k at L0 vs a working scale of 16).
            queries = self.draft_queries.expand(batch_size, -1, -1).to(prompt.dtype)
            # Through __call__ (forward is decode) so a compiled decompressor is used (PlZonkey).
            draft_in = torch.cat([prompt, queries], dim=1)
            if self.decompressor_encoder:
                # No existence yet (it is read from this draft): every query counts fully.
                drafted = _run_compiled_stack(
                    self.decompressor, (draft_in,), draft_in, None, isolated_prefix=prompt_len,
                    queries_apart=bool(getattr(Config, "DECOMPRESSOR_QUERIES_APART", False)),
                )[:, prompt_len:, :]
            else:
                drafted = _run_compiled_stack(self.decompressor, (draft_in,), draft_in)[:, prompt_len:, :]
            vectors = F.normalize(drafted, p=2, dim=-1) * self.dim_norm
        else:
            # Legacy 27-step self-feeding unroll (kept so old checkpoints decode as trained).
            vectors = self.decompressor.generate(prompt, Config.MAX_SEQ_LENGTHS[self.level])[:, prompt_len:, :]
        # The bidirectional denoiser needs the exact time/self-condition/code values, not a
        # decoder rewrite of its conditioning: identity path for all prompt information.
        decompressed = torch.cat([prompt, vectors], dim=1)
        bos_probability = self.compute_bos_probability(vectors)
        is_real_inferred = self.bos_probs_to_inferred_real_position(bos_probability)

        cum_not_eos_expanded = torch.cat([
            self.ones.expand(decompressed.shape[0], -1),
            is_real_inferred
        ], dim=1)
        reads_draft = self._level_setting("BOUNDARY_HEAD_READS_DRAFT", False)
        dyn_tensors = (decompressed, cum_not_eos_expanded, vectors) if reads_draft else (decompressed, cum_not_eos_expanded)
        layer_existence = None
        if self.existence_per_layer:
            denoised, later = _run_compiled_stack(
                self.denoiser, dyn_tensors, decompressed, cum_not_eos_expanded,
                existence_fn=self._existence_fn,
                existence_args=(vectors,) if reads_draft else (),
            )
            layer_existence = [is_real_inferred] + [e[:, prompt_len:] for e in later]
        else:
            denoised = _run_compiled_stack(self.denoiser, dyn_tensors, decompressed, cum_not_eos_expanded)
        denoised = denoised[:, prompt_len:, :]
        denoised = self.norm_tokens(denoised)
        # BOUNDARY_HEAD_READS_DRAFT: the head reads the output plus the draft. Above level 0 the
        # output must equal the child codes to a fraction of a degree, so it has no room to say
        # where the unit ends; the draft is free and does know (475k, level 1: a linear probe
        # on the draft finds the unit's end in 98% of windows, on the output in 24%, and the
        # head on the output stayed at a constant hazard for the whole run). Off: old
        # checkpoints decode as they were trained.
        head_in = denoised + vectors if reads_draft else denoised
        dbos_probability = self.compute_bos_probability(head_in)
        is_real_inferred = self.bos_probs_to_inferred_real_position(dbos_probability)
        if return_layer_existence:
            return denoised, is_real_inferred, layer_existence
        return denoised, is_real_inferred



    def calculated_coherence_score(self, compressed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute coherence score (now as probability after sigmoid) and lower-level vectors.
        Sigmoid moved inside as requested.
        """

        decompressed = self.decompressor.generate(compressed, Config.MAX_SEQ_LENGTHS[self.level])
        vectors = decompressed[:, Config.COMPRESSION_VECTORS[self.level]:]

        bos_probability = self.compute_bos_probability(vectors)
        is_real_inferred = self.bos_probs_to_inferred_real_position(bos_probability)

        cum_not_eos_expanded = torch.cat([
            self.ones[:, :Config.COMPRESSION_VECTORS[self.level]].expand(decompressed.shape[0], -1),
            is_real_inferred
        ], dim=1)

        denoised = _run_compiled_stack(self.denoiser, (decompressed, cum_not_eos_expanded), decompressed, cum_not_eos_expanded)

        # Raw logit
        d1 = F.normalize(denoised[:, :Config.COMPRESSION_VECTORS[self.level], :].view(denoised.shape[0], -1), p=2, dim=-1) * self.upwards_norm
        d2 = F.normalize(compressed.view(denoised.shape[0], -1), p=2, dim=-1) * self.upwards_norm #should alread be normalized like this
        signal = d1-d2
        raw_score = self.signal_coherence(signal / math.sqrt(self.upwards_d_model))
        
        # Sigmoid moved inside → now returns probability (as you requested)
        coherence_prob = torch.sigmoid(raw_score)

        lower_level_vectors = denoised[:, Config.COMPRESSION_VECTORS[self.level]:, :]
        lower_level_vectors = F.normalize(lower_level_vectors, p=2, dim=-1) * self.dim_norm

        return coherence_prob, lower_level_vectors    
    
    # def get_level_coherence_loss(self, compressed: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    #     """
    #     Coherence regularizer for compressed vectors at this level.
    #     - In-level: regression predicting cleanliness (1.0 = clean / real-word-like vector)
    #       • 25% pure noise → target = 0.0
    #       • 25% clean compressed vectors → target = 1.0
    #       • 50% clean + Uniform(0,1) added noise → target = 1.0 - noise_level
    #     - Cross-level penalty: kept EXACTLY as in your current file (including your stop-gradient formula)
    #       Goal remains: push lower_mean_coherence → 1.0 so level-1 produces vectors that level-0 sees as clean words.
    #     """
    #     batch_size = compressed.shape[0]
    #     num_samples = min(N, batch_size)

    #     # Level 1: skip in-level coherence loss entirely, only compute cross-level penalty
    #     if self.level == Config.AGENT_LEVELS - 1:
    #         in_level_coherence_loss = compressed.new_zeros(())
    #         sample_indices = torch.randint(0, batch_size, (num_samples,), device=compressed.device)
    #         _, random_lower_level_vectors = self.calculated_coherence_score(compressed[sample_indices])
    #     else:
    #         device = compressed.device
    #         dtype = compressed.dtype

    #         # 25% pure noise → target = 0.0
    #         num_pure = max(1, int(num_samples * 0.25))
    #         pure_noise = torch.randn(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model,
    #                                  device=device, dtype=dtype)
    #         pure_noise = F.normalize(pure_noise.view(num_pure, -1), p=2, dim=-1) * self.upwards_norm
    #         pure_noise = pure_noise.view(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model)

    #         # 25% clean → target = 1.0
    #         num_clean = max(1, int(num_samples * 0.25))
    #         clean_indices = torch.randint(0, batch_size, (num_clean,), device=device)
    #         clean_part = compressed[clean_indices]

    #         # 50% clean + Uniform(0,1) noise → target = 1.0 - noise_level
    #         num_noisy = num_samples - num_pure - num_clean
    #         noise_levels = torch.rand(num_noisy, device=device)   # Uniform[0,1]
    #         noisy_indices = torch.randint(0, batch_size, (num_noisy,), device=device)
    #         noisy_part = compressed[noisy_indices].clone()
    #         noisy_part = self.add_noise(noisy_part, noise_levels)

    #         # Concatenate for one forward pass
    #         all_samples = torch.cat([pure_noise, clean_part, noisy_part], dim=0) #maybe todo later: have clean-clean_mean

    #         # Target cleanliness (this is the label we want the head to predict accurately)
    #         target_clean = torch.cat([
    #             torch.zeros(num_pure, device=device),      # pure noise
    #             torch.ones(num_clean, device=device),      # clean
    #             1.0 - noise_levels                         # noisy-clean
    #         ], dim=0)

    #         # Forward through your existing calculated_coherence_score (returns probability after sigmoid)
    #         pred_clean, random_lower_level_vectors = self.calculated_coherence_score(all_samples)

    #         # LK loss
    #         in_level_coherence_loss = F.binary_cross_entropy(pred_clean.squeeze(-1), target_clean) - F.binary_cross_entropy(target_clean, target_clean)

    #         if self.level == 0:
    #             return in_level_coherence_loss, compressed.new_zeros(())

    #     # === CROSS-LEVEL PENALTY — EXACTLY as you have it now (unchanged) ===
    #     prev_comp = Config.COMPRESSION_VECTORS[self.level - 1]
    #     prev_d_model = Config.D_MODEL[self.level - 1]

    #     lower_bos_probs = self.compute_bos_probability(random_lower_level_vectors)
    #     lower_is_real = self.bos_probs_to_inferred_real_position(lower_bos_probs)

    #     sample_weights = lower_is_real.reshape(-1).clamp_min(Config.EPS)
    #     sample_probs = sample_weights / sample_weights.sum()

    #     num_selected = max(1, num_samples * Config.COMPRESSION_VECTORS[self.level])
    #     sampled_indices = torch.multinomial(sample_probs, num_selected, replacement=True)

    #     flat_lower_vectors = random_lower_level_vectors.reshape(-1, self.d_model)
    #     selected_flat = flat_lower_vectors[sampled_indices]
    #     selected_compressed = selected_flat.view(num_selected, prev_comp, prev_d_model)

    #     lower_scores, _ = self.previous_layer.calculated_coherence_score(selected_compressed)
    #     lower_scores_detached, _ = self.previous_layer.calculated_coherence_score(selected_compressed.detach())
    #     lower_scores = (lower_scores - lower_scores_detached) + lower_scores.detach()

    #     lower_mean_coherence = lower_scores.mean()
    #     cross_level_penalty = 1.0 - lower_mean_coherence

    #     return in_level_coherence_loss, cross_level_penalty    

    # def get_level_coherence_loss(self, compressed: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    #     """
    #     In-level loss is now purely discriminator-based (optimized).
    #     Returns (in_level_coherence_loss, cross_level_penalty)
    #     - in_level_coherence_loss : value == full BCE loss
    #                                 gradients: -d(full_loss)/d(generator/compressor/coherence_discriminator)
    #                                            +d(full_loss)/d(discriminator)
    #     """
    #     batch_size = compressed.shape[0]
    #     device = compressed.device
    #     dtype = compressed.dtype
    #     num_samples = min(N, batch_size)

    #     if self.level == Config.AGENT_LEVELS - 1:
    #         # Level 1: only cross-level (exactly as before)
    #         in_level_coherence_loss = compressed.new_zeros(())
    #         sample_indices = torch.randint(0, batch_size, (num_samples,), device=device)
    #         _, random_lower_level_vectors = self.calculated_coherence_score(compressed[sample_indices])
    #     else:
    #         # Calculate counts (prefer clean division, reduce pure if necessary)
    #         num_real = int(num_samples * 0.35)
    #         num_hard = int(num_samples * 0.35)
    #         num_pure = num_samples - num_real - num_hard   

    #         real_indices = torch.randint(0, batch_size, (num_real,), device=device)
    #         real_samples = compressed[real_indices]

    #         pure_noise = torch.randn(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model,
    #                                  device=device, dtype=dtype)
    #         pure_noise = F.normalize(pure_noise.view(num_pure, -1), p=2, dim=-1) * self.upwards_norm
    #         pure_noise = pure_noise.view(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model)

    #         hard_base = torch.randn(num_hard, Config.COMPRESSION_VECTORS[self.level], self.d_model,
    #                                 device=device, dtype=dtype)
    #         hard_base = F.normalize(hard_base.view(num_hard, -1), p=2, dim=-1) * self.upwards_norm
    #         hard_samples = F.normalize(hard_base + self.coherence_generator(hard_base), p=2, dim=-1) * self.upwards_norm
    #         hard_samples = hard_samples.view(num_hard, Config.COMPRESSION_VECTORS[self.level], self.d_model)

    #         # Concatenate all samples (once)
    #         all_samples = torch.cat([real_samples, hard_samples, pure_noise], dim=0)

    #         # Targets for discriminator loss (real = 1.0, fake = 0.0)
    #         target = torch.cat([
    #             torch.ones(num_real, device=device, dtype=dtype),
    #             torch.zeros(num_hard + num_pure, device=device, dtype=dtype)
    #         ], dim=0)

    #         # === Full forward (gradients everywhere, needed for lower vectors + full_loss) ===
    #         pred_full, random_lower_level_vectors = self.calculated_coherence_score(all_samples)
    #         pred_full = pred_full.squeeze(-1)
    #         full_loss = F.binary_cross_entropy(pred_full, target)

    #         pred_hard_disc_only, _ = self.calculated_coherence_score(hard_samples.detach())
    #         pred_hard_disc_only = pred_hard_disc_only.squeeze(-1)

    #         pred_no_g_grad = torch.cat([
    #             pred_full[:num_real],          # real: no generator grad
    #             pred_hard_disc_only,                    # hard: discriminator-only grad
    #             pred_full[num_real + num_hard:]  # pure: no generator grad
    #         ], dim=0)

    #         no_g_grad_loss = F.binary_cross_entropy(pred_no_g_grad, target)

    #         in_level_coherence_loss = (2 * no_g_grad_loss - full_loss).mean()

    #         if self.level == 0:
    #             return in_level_coherence_loss, compressed.new_zeros(())

    #     # === CROSS-LEVEL PENALTY — EXACTLY as you have it now (unchanged) ===
    #     prev_comp = Config.COMPRESSION_VECTORS[self.level - 1]
    #     prev_d_model = Config.D_MODEL[self.level - 1]

    #     lower_bos_probs = self.compute_bos_probability(random_lower_level_vectors)
    #     lower_is_real = self.bos_probs_to_inferred_real_position(lower_bos_probs)

    #     sample_weights = lower_is_real.reshape(-1).clamp_min(Config.EPS)
    #     sample_probs = sample_weights / sample_weights.sum()

    #     num_selected = max(1, num_samples * Config.COMPRESSION_VECTORS[self.level])
    #     sampled_indices = torch.multinomial(sample_probs, num_selected, replacement=True)

    #     flat_lower_vectors = random_lower_level_vectors.reshape(-1, self.d_model)
    #     selected_flat = flat_lower_vectors[sampled_indices]
    #     selected_compressed = selected_flat.view(num_selected, prev_comp, prev_d_model)

    #     lower_scores, _ = self.previous_layer.calculated_coherence_score(selected_compressed)
    #     lower_scores_detached, _ = self.previous_layer.calculated_coherence_score(selected_compressed.detach())
    #     lower_scores = (lower_scores - lower_scores_detached) + lower_scores.detach()

    #     lower_mean_coherence = lower_scores.mean()
    #     cross_level_penalty = 1.0 - lower_mean_coherence

    #     return in_level_coherence_loss, cross_level_penalty    

    def get_level_coherence_loss(self, compressed: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Regression version (KL-style centering) with your mixed hard examples.
        25% clean → target=1.0
        25% pure noise → target=0.0
        50% mixed: v1=noise, v2=v1+generator(v1), mixed=w*v1+(1-w)*v2, label=w (w~U(0,1))
        Uses your detach trick for gradient separation.
        """
        batch_size = compressed.shape[0]
        device = compressed.device
        dtype = compressed.dtype
        num_samples = min(N, batch_size)

        if self.level == Config.AGENT_LEVELS - 1:
            # Level 1: only cross-level (exactly as you have it)
            in_level_coherence_loss = compressed.new_zeros(())
            sample_indices = torch.randint(0, batch_size, (num_samples,), device=device)
            _, random_lower_level_vectors = self.calculated_coherence_score(compressed[sample_indices])
        else:
            # 25% clean
            num_clean = int(num_samples * 0.25)
            clean_indices = torch.randint(0, batch_size, (num_clean,), device=device)
            clean_samples = compressed[clean_indices]

            # 25% pure noise
            num_pure = int(num_samples * 0.25)
            pure_noise = torch.randn(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model,
                                     device=device, dtype=dtype)
            pure_noise = F.normalize(pure_noise.view(num_pure, -1), p=2, dim=-1) * self.upwards_norm
            pure_noise = pure_noise.view(num_pure, Config.COMPRESSION_VECTORS[self.level], self.d_model)

            # 50% mixed hard examples
            num_mixed = num_samples - num_clean - num_pure
            w = torch.rand(num_mixed, device=device)   # U(0,1)

            v1 = torch.randn(num_mixed, Config.COMPRESSION_VECTORS[self.level], self.d_model,
                             device=device, dtype=dtype)
            v1 = F.normalize(v1.view(num_mixed, -1), p=2, dim=-1) * self.upwards_norm

            v2 = v1 + self.coherence_generator(v1)
            v2 = F.normalize(v2, p=2, dim=-1) * self.upwards_norm

            mixed_samples = w.unsqueeze(-1) * v1 + (1 - w.unsqueeze(-1)) * v2
            mixed_samples = F.normalize(mixed_samples.view(num_mixed, -1), p=2, dim=-1) * self.upwards_norm
            mixed_samples = mixed_samples.view(num_mixed, Config.COMPRESSION_VECTORS[self.level], self.d_model)

            # Concatenate
            all_samples = torch.cat([clean_samples, pure_noise, mixed_samples], dim=0)

            # Targets for regression
            target = torch.cat([
                torch.ones(num_clean, device=device, dtype=dtype),
                torch.zeros(num_pure, device=device, dtype=dtype),
                w
            ], dim=0)

            # === Full forward ===
            pred, random_lower_level_vectors = self.calculated_coherence_score(all_samples)
            pred = pred.squeeze(-1)

            full_loss = F.binary_cross_entropy(pred, target) - F.binary_cross_entropy(target, target)

            # === Detached forward for the "hardener-only" part ===
            # pred_no_g_grad, _ = self.calculated_coherence_score(all_samples.detach())
            mixed_scores, no_grad_random_lower_level_vectors = self.calculated_coherence_score(mixed_samples.detach())
            pred_no_g_grad = torch.cat([
                pred[:num_clean + num_pure],
                mixed_scores.squeeze(-1)
            ], dim=0)
            pred_no_g_grad = pred_no_g_grad
            no_g_grad_loss = F.binary_cross_entropy(pred_no_g_grad, target) - F.binary_cross_entropy(target, target)

            only_g_grad_loss = (full_loss - no_g_grad_loss)
            only_d_grad_loss = (full_loss - only_g_grad_loss)
            in_level_coherence_loss = (only_d_grad_loss - (0.1*only_g_grad_loss + 0.9*only_g_grad_loss.detach())).mean()
            # same mangitude as full_loss, opposite grad sign on g, 0.1 of grad strength on g  

            if self.level > 0:
                random_lower_level_vectors = torch.cat([random_lower_level_vectors[:num_clean + num_pure], no_grad_random_lower_level_vectors[:num_mixed]], dim=0)

        # === CROSS-LEVEL PENALTY — EXACTLY as in your current code (unchanged) ===
        if self.level == 0:
            return in_level_coherence_loss, compressed.new_zeros(())

        prev_comp = Config.COMPRESSION_VECTORS[self.level - 1]
        prev_d_model = Config.D_MODEL[self.level - 1]

        lower_bos_probs = self.compute_bos_probability(random_lower_level_vectors)
        lower_is_real = self.bos_probs_to_inferred_real_position(lower_bos_probs)

        sample_weights = lower_is_real.reshape(-1).clamp_min(Config.EPS)
        sample_probs = sample_weights / sample_weights.sum()

        num_selected = max(1, num_samples * Config.COMPRESSION_VECTORS[self.level])
        sampled_indices = torch.multinomial(sample_probs, num_selected, replacement=True)

        flat_lower_vectors = random_lower_level_vectors.reshape(-1, self.d_model)
        selected_flat = flat_lower_vectors[sampled_indices]
        selected_compressed = selected_flat.view(num_selected, prev_comp, prev_d_model)

        lower_scores, _ = self.previous_layer.calculated_coherence_score(selected_compressed)
        lower_scores_detached, _ = self.previous_layer.calculated_coherence_score(selected_compressed.detach())
        lower_scores = (lower_scores - lower_scores_detached) + lower_scores.detach()

        lower_mean_coherence = lower_scores.mean()
        cross_level_penalty = 1.0 - lower_mean_coherence

        return in_level_coherence_loss, cross_level_penalty
    
    
    def _denoise_and_reconstruct(
        self, 
        compressed: torch.Tensor, 
        input_sequence: Optional[torch.Tensor] = None, 
        all_sentence_bos_probs: Optional[torch.Tensor] = None, 
        noise_level: Optional[torch.Tensor] = None, 
        splitter_existence_share: Optional[torch.Tensor] = None, 
        token_ids: Optional[torch.Tensor] = None, 
        num_sentences_per_doc: Optional[torch.Tensor] = None, 
        previous_denoised: Optional[torch.Tensor] = None,
        original_position: Optional[torch.Tensor] = None,
        clean=False,
        fake_negatives: Optional[torch.Tensor] = None,
        self_cond: Optional[torch.Tensor] = None,
        skip_add_noise: bool = False,
        x0_target: Optional[torch.Tensor] = None,
        compute_flow_loss: bool = False,
        detach_targets: bool = False,
        gate_codes: Optional[torch.Tensor] = None,
        gate_ids: Optional[torch.Tensor] = None,
        extra_negatives: Optional[dict] = None,
        self_cond_keep: Optional[torch.Tensor] = None,
        path_weight: Optional[float] = None,
        flow_mid_weight: Optional[torch.Tensor] = None,
        flow_fresh: Optional[torch.Tensor] = None,
        return_identifiable: bool = False,
        ) -> Tuple[torch.Tensor, Optional[dict], torch.Tensor]:
        # Flow-matching corruption: interpolate the clean compressed vector toward
        # noise along the geodesic by fraction `noise_level` (0 = clean, 1 = noise).
        # skip_add_noise: `compressed` is already the state at `noise_level`
        # (on-path FM sample, or a parent code decoded with treat_as_noisy=True).
        # detach_targets: generative pass, the reconstruction targets (child codes, or the
        # char table at level 0) are data and receive no gradient.
        # gate_codes / gate_ids: the batch's clean codes and their content ids; enable the
        # identifiability gate.
        # extra_negatives: clean pass at levels >= 1 only; context guesses and mined neighbours
        # appended to the reconstruction's negatives (see _extra_negative_sims).
        # previous_denoised + path_weight: DDMM pass only; the decoded estimate the state was built
        # from, and the share of the reconstruction loss that scores the answer against the path
        # from that estimate to the truth (losses/reconstruction.py, _token_path_ce).
        noisy_compressed = compressed if skip_add_noise else self.add_noise(compressed, noise_level)
        denoised, is_real_inferred, layer_existence = self.compressed_to_denoised(
            noisy_compressed, noise_level, self_cond=self_cond, self_cond_keep=self_cond_keep,
            return_layer_existence=True)

        if input_sequence is None:
            return denoised, None, is_real_inferred

        # === Data-prediction (x0) reconstruction + BOS loss, supervised at every flow-time t ===
        with torch.no_grad():
            is_real_label = self.bos_probs_to_inferred_real_position(all_sentence_bos_probs)

        # The data-prediction estimate x1_hat = compress(denoised) is needed by the flow loss
        # (with gradient) and by the identifiability gate (without). FLOW_FREEZE_COMPRESSOR routes
        # the flow gradient into (denoised, is_real_inferred) via _frozen_compressor_flow without
        # _frozen_parameters(self.compressor), leaving the compressor's parameters untouched
        # and freeing compress()'s activations immediately during forward.
        freeze_flow_comp = compute_flow_loss and detach_targets and bool(getattr(Config, "FLOW_FREEZE_COMPRESSOR", False))
        need_ident = ((not clean) and gate_codes is not None and gate_ids is not None
                      and bool(getattr(Config, "IDENTIFIABILITY_GATE", False)))
        precomputed_flow = None
        if freeze_flow_comp:
            flow_target_early = compressed if x0_target is None else x0_target
            precomputed_flow, identifiable = self._frozen_compressor_flow(
                denoised, is_real_inferred, noisy_compressed, flow_target_early,
                flow_mid_weight=flow_mid_weight, flow_fresh=flow_fresh,
                need_identifiable=need_ident, gate_codes=gate_codes, gate_ids=gate_ids,
            )
            x1_hat = None
        elif compute_flow_loss:
            x1_hat = self.compress(denoised, is_real_inferred)
        else:
            x1_hat = None

        # Per-sample (1-t)^p on sequence recon for non-clean passes. Divide-by-existence
        # (not by gated mass) so high t actually shrinks the scalar. BOS is not gated.
        sample_weight = None
        if (not clean) and noise_level is not None:
            gate_p = float(getattr(Config, "SEQUENCE_RECON_T_GATE_POWER", 0.0))
            if gate_p != 0.0:
                t = noise_level.clamp(0.0, 1.0).reshape(-1)
                sample_weight = (1.0 - t).clamp(min=0.0) ** gate_p
        # loss/progress scores the reconstruction without the identifiability gate (it lets in
        # more samples as the model improves, which raises the gated loss) and without the
        # extra negatives (they get harder as the model improves): (1-t)^p only.
        progress_weight = sample_weight
        if not freeze_flow_comp:
            identifiable = None
            if need_ident:
                with torch.no_grad():
                    estimate = x1_hat.detach() if x1_hat is not None else self.compress(denoised.detach(), is_real_inferred.detach())
                    identifiable = self._identifiability(estimate, gate_codes, gate_ids)
        if identifiable is not None:
            sample_weight = identifiable if sample_weight is None else sample_weight * identifiable

        # The losses compare whole children: at k > 1 a child is k tokens (the stacks and
        # compress above work on the tokens), so every per-position tensor is viewed per child.
        den_c, real_c, seq_c = denoised, is_real_inferred, input_sequence
        share_c, label_c, pos_c = splitter_existence_share, is_real_label, original_position
        if self.k > 1:
            den_c, seq_c = self.as_children(denoised), self.as_children(input_sequence)
            real_c, share_c, label_c = is_real_inferred[:, ::self.k], splitter_existence_share[:, ::self.k], is_real_label[:, ::self.k]
            if original_position is not None:            # (doc, child position)
                pos_c = original_position[:, ::self.k].clone()
                pos_c[..., 1] = pos_c[..., 1] // self.k

        progress = {}
        target_sequence = seq_c.detach() if detach_targets else seq_c
        path_prev = None
        if path_weight and previous_denoised is not None:
            path_prev = previous_denoised.detach()
        path_w = float(path_weight) if path_prev is not None else None
        if self.level == 0:
            reconstruction_loss, _ = calculate_token_loss(
                token_ids, denoised, splitter_existence_share, self.previous_layer,
                previous_denoised=path_prev, path_weight=path_w,
                noise_level=noise_level, regression_power=Config.REGRESSION_T_POWER,
                sample_weight=sample_weight, detach_table=detach_targets,
                metric_out=progress, metric_sample_weight=progress_weight)
        else:
            extra_neg_sim = None
            n_edit_neg = 0
            if extra_negatives is not None:
                extra_neg_sim = self._extra_negative_sims(den_c, share_c, extra_negatives)
                if extra_negatives.get("edit_codes") is not None:
                    n_edit_neg = int(extra_negatives["edit_codes"].shape[2])
            reconstruction_loss, _ = calculate_reconstruction_loss(
                denoised=den_c,
                is_real_inferred=real_c,
                target_sequences=target_sequence,
                splitter_existence_share=share_c,
                previous_denoised=None if path_prev is None else self.as_children(path_prev), path_weight=path_w,
                fake_negatives=fake_negatives,
                noise_level=noise_level, regression_power=Config.REGRESSION_T_POWER,
                sample_weight=sample_weight,
                extra_neg_sim=extra_neg_sim,
                num_edit_negatives=n_edit_neg,
                metric_out=progress, metric_sample_weight=progress_weight,
                source_ids=slot_source_ids(pos_c))

        dbos_ce_loss = bce(real_c, label_c, reduction='none')[:, 1:].mean() - bce(label_c, label_c, reduction='none')[:, 1:].mean()

        losses = {
            "reconstruction_loss": reconstruction_loss,
            "bos_loss": dbos_ce_loss * Config.EXISTS_WEIGHT[self.level],
        }
        if layer_existence is not None:
            # Config.EXISTENCE_PER_LAYER: the estimates the Denoiser's layers attended with (the
            # draft's and the one read after every layer but the last) get the loss of the final
            # one, averaged over them. Its own term (training_forward names it layer_<pass>_bos_loss),
            # outside loss/progress and outside the level's mean (models/zonkey.py, EXTRA_LOSS_PREFIXES).
            layer_c = [e[:, ::self.k] if self.k > 1 else e for e in layer_existence]
            if self.exists_layer_weight > 0:
                label_entropy = bce(label_c, label_c, reduction='none')[:, 1:].mean()
                per_layer = torch.stack([bce(e, label_c, reduction='none')[:, 1:].mean() for e in layer_c]).mean()
                losses["layer_bos_loss"] = ((per_layer - label_entropy)
                                            * Config.EXISTS_WEIGHT[self.level] * self.exists_layer_weight)
        if "value" in progress:
            # Not a loss term and not "metric_"-prefixed: training_forward scales it like
            # reconstruction_loss and logs it as metric_progress_<name>.
            losses["progress_reconstruction_loss"] = progress["value"]
        if identifiable is not None:
            losses["metric_identifiable"] = identifiable.mean().detach()
            if return_identifiable:
                losses["_identifiable"] = identifiable.detach()
        if "path_ce" in progress:
            losses["metric_path_ce"] = progress["path_ce"]
            losses["metric_path_t"] = progress["path_t"]
        if clean:
            metric_weights = share_c.detach()
            metric_denom = metric_weights.sum().clamp_min(Config.EPS)
            losses["metric_clean_existence_mae"] = (
                ((real_c.detach() - label_c).abs() * metric_weights).sum()
                / metric_denom
            ).detach()
            if layer_existence is not None:
                # The same error for the draft's estimate and, averaged, for the ones read
                # between the layers; and how far the draft's unit length is from the label's.
                losses["metric_draft_existence_mae"] = (
                    ((layer_c[0].detach() - label_c).abs() * metric_weights).sum() / metric_denom).detach()
                if len(layer_c) > 1:
                    between = torch.stack([((e.detach() - label_c).abs() * metric_weights).sum() for e in layer_c[1:]]).mean()
                    losses["metric_layer_existence_mae"] = (between / metric_denom).detach()
                losses["metric_draft_length_error"] = (layer_c[0].detach().sum(1) - label_c.sum(1)).abs().mean().detach()
                losses["metric_clean_length_error"] = (real_c.detach().sum(1) - label_c.sum(1)).abs().mean().detach()
            if self.level == 0:
                decoded_norm = F.normalize(denoised.detach(), p=2, dim=-1)
                token_norm = F.normalize(self.previous_layer.weight.detach(), p=2, dim=-1)
                predicted_ids = torch.matmul(decoded_norm, token_norm.t()).argmax(-1)
                losses["metric_clean_token_accuracy"] = (
                    ((predicted_ids == token_ids).to(metric_weights.dtype) * metric_weights).sum()
                    / metric_denom
                ).detach()
                # Text behind the unit (diagnostics only, clean decode). u = the first position the
                # Splitter gives to the next unit (label below 0.5). How much of the loss weight
                # lies behind u, what the Splitter and the decoding module say at u, and whether
                # the decoding module still spells the 1st, 3rd and 6th character behind the unit.
                win, L_ = label_c.shape
                u = (label_c > 0.5).sum(1)
                ar = torch.arange(L_, device=label_c.device).unsqueeze(0)
                rows = torch.arange(win, device=label_c.device)
                real_tok = token_ids > 1
                hit = predicted_ids == token_ids
                behind = (ar >= u.unsqueeze(1)) & real_tok
                losses["metric_tail_share"] = ((metric_weights * behind).sum() / metric_denom).detach()
                for name, off in (("1", 0), ("3", 2), ("6", 5)):
                    c = (u + off).clamp(max=L_ - 1)
                    ok = (u > 0) & (u + off < L_) & real_tok[rows, c]
                    n_ok = ok.sum().clamp_min(1)
                    losses["metric_tail_char_acc_" + name] = ((hit[rows, c] & ok).sum() / n_ok).detach()
                    if off == 0:
                        at_u = real_c.detach()[rows, c]
                        losses["metric_tail_existence"] = ((at_u * ok).sum() / n_ok).detach()
                        losses["metric_tail_label"] = ((label_c[rows, c] * ok).sum() / n_ok).detach()
                        if bool(ok.any()):
                            losses["metric_tail_existence_median"] = at_u[ok].float().median().detach()
            else:
                positive_cos = F.cosine_similarity(
                    den_c.detach(), seq_c.detach(), dim=-1)
                losses["metric_clean_positive_cosine"] = (
                    (positive_cos * metric_weights).sum() / metric_denom
                ).detach()

        # Spherical CFM on x0. The sampler integrates log(x_t, x0_hat)/t; training
        # compares the log-displacements themselves. Dividing by t first makes
        # ||Δv||² = ||Δlog||² / t², so any residual x0 error explodes as t→0 and
        # starves the high-t direction generation actually starts from.
        if compute_flow_loss:
            if precomputed_flow is not None:
                flow_loss_val, progress_flow_val = precomputed_flow
                losses["flow_velocity_loss"] = flow_loss_val
                if progress_flow_val is not None:
                    losses["progress_flow_velocity_loss"] = progress_flow_val
            else:
                flow_target = compressed if x0_target is None else x0_target
                B = x1_hat.shape[0]
                x_t_flat = F.normalize(noisy_compressed.reshape(B, -1), p=2, dim=-1)
                pred_flat = F.normalize(x1_hat.reshape(B, -1), p=2, dim=-1)
                target_flat = F.normalize(flow_target.reshape(B, -1), p=2, dim=-1)
                predicted_disp = self._sphere_log_map(x_t_flat, pred_flat)
                target_disp = self._sphere_log_map(x_t_flat, target_flat)
                per_sample_flow = (predicted_disp - target_disp).pow(2).sum(-1)
                if flow_mid_weight is not None:
                    flow_w_vec = flow_mid_weight.reshape(B).to(per_sample_flow.dtype)
                    if identifiable is not None:
                        ident_w = identifiable.reshape(B).to(per_sample_flow.dtype)
                        if flow_fresh is not None:
                            ident_w = torch.where(flow_fresh.reshape(B), torch.ones_like(ident_w), ident_w)
                        flow_w_vec = flow_w_vec * ident_w
                    losses["flow_velocity_loss"] = (per_sample_flow * flow_w_vec).mean()
                    losses["progress_flow_velocity_loss"] = per_sample_flow.detach().mean()
                else:
                    losses["flow_velocity_loss"] = per_sample_flow.mean()

        # Stitcher / document-reassembly losses only make sense near the data
        # manifold, so they are computed only on the clean (t~0) structural pass.
        if clean and getattr(Config, "STITCHER", True):
            _, stitcher_position_loss, stitcher_sequence_loss = self.stitcher(
                den_c, real_c, num_sentences_per_doc, original_position=pos_c,
                original_input_sequences=seq_c, all_p_exist_share=share_c, all_tokens=token_ids,
                assemble=False)
            losses["stitcher_position_loss"] = stitcher_position_loss
            if getattr(Config, "STITCHER_SEQUENCE_LOSS", True):
                losses["stitcher_sequence_loss"] = stitcher_sequence_loss * 0.01

        return denoised, losses, is_real_inferred

    @torch._dynamo.disable(recursive=False)
    def _frozen_compressor_flow(
        self,
        denoised: torch.Tensor,
        is_real_inferred: torch.Tensor,
        noisy_compressed: torch.Tensor,
        flow_target: torch.Tensor,
        flow_mid_weight: Optional[torch.Tensor],
        flow_fresh: Optional[torch.Tensor],
        need_identifiable: bool,
        gate_codes: Optional[torch.Tensor],
        gate_ids: Optional[torch.Tensor],
    ):
        """Compute flow_velocity_loss through self.compress(denoised, is_real_inferred) without
        mutating compressor requires_grad (which would disable stack_layers gradient checkpointing)
        and free compress()'s saved activations immediately via torch.autograd.grad into
        (denoised, is_real_inferred) only."""
        grad_on = torch.is_grad_enabled() and (denoised.requires_grad or is_real_inferred.requires_grad)
        den_leaf = denoised.detach().requires_grad_(grad_on and denoised.requires_grad)
        isr_leaf = is_real_inferred.detach().requires_grad_(grad_on and is_real_inferred.requires_grad)
        x1_hat = self._compress_for_input_grad(den_leaf, isr_leaf)

        identifiable = None
        if need_identifiable:
            with torch.no_grad():
                identifiable = self._identifiability(x1_hat.detach(), gate_codes, gate_ids)

        B = x1_hat.shape[0]
        x_t_flat = F.normalize(noisy_compressed.detach().reshape(B, -1), p=2, dim=-1)
        pred_flat = F.normalize(x1_hat.reshape(B, -1), p=2, dim=-1)
        target_flat = F.normalize(flow_target.detach().reshape(B, -1), p=2, dim=-1)
        predicted_disp = self._sphere_log_map(x_t_flat, pred_flat)
        target_disp = self._sphere_log_map(x_t_flat, target_flat)
        per_sample_flow = (predicted_disp - target_disp).pow(2).sum(-1)
        if flow_mid_weight is not None:
            flow_w_vec = flow_mid_weight.detach().reshape(B).to(per_sample_flow.dtype)
            if identifiable is not None:
                ident_w = identifiable.reshape(B).to(per_sample_flow.dtype)
                if flow_fresh is not None:
                    ident_w = torch.where(flow_fresh.reshape(B), torch.ones_like(ident_w), ident_w)
                flow_w_vec = flow_w_vec * ident_w
            flow_loss = (per_sample_flow * flow_w_vec).mean()
            progress_flow = per_sample_flow.detach().mean()
        else:
            flow_loss = per_sample_flow.mean()
            progress_flow = None

        if grad_on:
            inputs, origs = [], []
            if den_leaf.requires_grad:
                inputs.append(den_leaf)
                origs.append(denoised)
            if isr_leaf.requires_grad:
                inputs.append(isr_leaf)
                origs.append(is_real_inferred)
            grads = torch.autograd.grad(flow_loss, inputs, allow_unused=True)
            surrogate = flow_loss.detach()
            for orig, g in zip(origs, grads):
                if g is not None:
                    g_d = g.detach()
                    surrogate = surrogate + (orig * g_d).sum() - (orig.detach() * g_d).sum()
            flow_loss = surrogate

        return (flow_loss, progress_flow), identifiable

    @torch.no_grad()
    def _identifiability(self, estimate: torch.Tensor, codes: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Per-sample probability (no grad) that `estimate` picks its own source among the
        batch's clean `codes`, with the reconstruction losses' logit 2*atanh(cos). Windows
        with the same content id (identical owned text, utils/content_id.py) count as the
        same source, so repeated words or phrases are not penalized for being ambiguous with
        each other. This is data-defined and works the same at every level."""
        n = estimate.shape[0]
        e = F.normalize(estimate.reshape(n, -1).float(), p=2, dim=-1)
        c = F.normalize(codes.reshape(n, -1).float(), p=2, dim=-1)
        # IDENTIFIABILITY_POOL: the estimate competes against its own code and pool - 1 codes
        # drawn from the batch (one draw for all rows), not against the whole batch. Against
        # the whole batch the gate shrinks as the batch grows: with 8k level-0 windows an
        # estimate 2 degrees from its code scored 0.12, the mean gate was 0.04-0.08 at every
        # level and the gated reconstruction loss was all but switched off.
        pools, level = getattr(Config, "IDENTIFIABILITY_POOL", None), getattr(self, "level", None)
        pool = pools[level] if pools is not None and level is not None and level < len(pools) else None
        if pool is None or int(pool) <= 0 or n <= int(pool):
            logits = 2 * torch.atanh((e @ c.t()).clamp(-1 + 1e-6, 1 - 1e-6))
            probs = torch.softmax(logits, dim=-1)
            same_source = (ids[:, None] == ids[None, :]) & (ids[:, None] >= 0)
            same_source = same_source | torch.eye(n, dtype=torch.bool, device=ids.device)
            return (probs * same_source.to(probs.dtype)).sum(-1).clamp(0.0, 1.0)
        idx = torch.randperm(n, device=e.device)[:int(pool) - 1]
        own = 2 * torch.atanh((e * c).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
        others = 2 * torch.atanh((e @ c[idx].t()).clamp(-1 + 1e-6, 1 - 1e-6))
        rows = torch.arange(n, device=e.device)
        others = others.masked_fill(idx[None, :] == rows[:, None], float("-inf"))   # own code drawn: count it once
        probs = torch.softmax(torch.cat([own[:, None], others], dim=-1), dim=-1)
        same_source = (ids[idx][None, :] == ids[:, None]) & (ids[:, None] >= 0)
        return (probs[:, 0] + (probs[:, 1:] * same_source.to(probs.dtype)).sum(-1)).clamp(0.0, 1.0)

    def _extra_negative_sims(self, denoised: torch.Tensor, share: torch.Tensor, extra: dict) -> torch.Tensor:
        """Cosines [B, L, K] of the prediction to extra negatives, -1 where unavailable (C5).

        guess / has_guess: the MLM path's context guess for the slot (no grad, raw, never
        snapped). bank / bank_ids / target_ids: mined negatives, the MINED_NEGATIVES_K real child
        codes nearest to the prediction whose content id differs from the slot's target. The
        bank is detached, so mining only sharpens this level's prediction."""
        B, L, D = denoised.shape
        d_n = F.normalize(denoised.reshape(B * L, D), p=2, dim=-1)
        cols = []
        guess = extra.get("guess")
        if guess is not None:
            g_n = F.normalize(guess.reshape(B * L, D).detach(), p=2, dim=-1)
            gcos = (d_n * g_n).sum(-1)
            has = extra["has_guess"].reshape(-1)
            cols.append(torch.where(has, gcos, torch.full_like(gcos, -1.0)).unsqueeze(1))
        bank = extra.get("bank")
        k = int(getattr(Config, "MINED_NEGATIVES_K", 0))
        if bank is not None and bank.shape[0] > 0 and k > 0:
            k = min(k, bank.shape[0])
            with torch.no_grad():   # the search, in row chunks; only the k picked cosines carry a gradient
                tgt = extra["target_ids"].reshape(-1)
                top_vals, tops = [], []
                for a in range(0, max(B * L, 1), 4096):
                    same = (extra["bank_ids"][None, :] == tgt[a:a + 4096, None]) | (extra["bank_ids"][None, :] < 0)
                    v, i = (d_n[a:a + 4096] @ bank.t()).masked_fill(same, -2.0).topk(k, dim=-1)
                    top_vals.append(v)
                    tops.append(i)
                top = torch.cat(tops)
                ok = (torch.cat(top_vals) > -1.5) & ((tgt >= 0) & (share.reshape(-1) > 0)).unsqueeze(1)
            mined = gathered_dot(d_n, bank, top)                   # gradient to the prediction only
            cols.append(torch.where(ok, mined, torch.full_like(mined, -1.0)))
        edit_codes = extra.get("edit_codes")
        if edit_codes is not None:
            k_ed = edit_codes.shape[2]
            e_n = edit_codes.reshape(B * L, k_ed, D).detach().to(d_n.dtype)
            ecos = (d_n.unsqueeze(1) * e_n).sum(-1)
            eok = extra["edit_valid"].reshape(B * L, k_ed) & (share.reshape(-1, 1) > 0)
            cols.append(torch.where(eok, ecos, torch.full_like(ecos, -1.0)))
        if not cols:
            return None
        return torch.cat(cols, dim=-1).reshape(B, L, -1)

    @torch.no_grad()
    def _mlm_alternatives(self, input_sequence: torch.Tensor, is_real_inferred: torch.Tensor,
                          share: torch.Tensor):
        """Context guesses for the reconstruction's extra negatives (C5a), no grad.

        MLM_ALT_PASSES complementary masks over the children with share > 0, each masking a
        MLM_ALT_FRACTION of them with the MASK vector only, run through exactly the denoiser
        path of calculate_mlm_loss: a child's k tokens are masked together and its guess is
        normalized per child. Returns guess [B, L // k, k * D] and has_guess [B, L // k]."""
        B, L, D = input_sequence.shape
        frac = float(getattr(Config, "MLM_ALT_FRACTION", 0.25))
        passes = int(getattr(Config, "MLM_ALT_PASSES", 2))
        unit_share = share[:, ::self.k]
        r = torch.rand(unit_share.shape, device=input_sequence.device)
        guess = torch.zeros_like(input_sequence)
        has = torch.zeros(unit_share.shape, dtype=torch.bool, device=input_sequence.device)
        mask_vec = self.mask_vector.view(1, 1, D).to(input_sequence.dtype)
        prefix = self._mlm_denoiser_prefix(B, input_sequence.dtype)
        P = prefix.shape[1]
        existence = torch.cat([torch.ones(B, P, device=is_real_inferred.device, dtype=is_real_inferred.dtype),
                               is_real_inferred], dim=1)
        for i in range(passes):
            m = (unit_share > 0) & (r >= i * frac) & (r < (i + 1) * frac)
            m_tok = m.repeat_interleave(self.k, dim=1).unsqueeze(-1)
            x = torch.where(m_tok, mask_vec.expand(B, L, D), input_sequence)
            x = torch.cat([prefix, x], dim=1)
            out = self.norm_tokens(_run_compiled_stack(self.denoiser, (x, existence), x, existence)[:, P:])
            guess = torch.where(m_tok, out, guess)
            has = has | m
        return self.as_children(guess), has

    def _mlm_denoiser_prefix(self, batch: int, dtype) -> torch.Tensor:
        """The denoiser's prompt for sequence (MLM-style) inputs: [time at t=0, null
        self-condition, the compressor's CLS vectors in place of a code], the same
        self.prompt_len-token layout as compressed_to_denoised's [time, self-condition,
        code x CV]. The sequence then starts at position self.prompt_len in both uses, so what
        the shared denoiser learns from MLM lines up with what it does when it decodes."""
        zeros = torch.zeros(batch, device=self.null_self_cond.device)
        time_tok = self.time_embedding(zeros).to(dtype).unsqueeze(1)
        sc_tok = self.null_self_cond.to(dtype).view(1, 1, -1).expand(batch, 1, -1)
        cls = self.compressor_cls_emd.expand(batch, -1, -1).to(dtype)
        return torch.cat([time_tok, sc_tok, cls], dim=1)

    def _neighbor_margin(self, codes: torch.Tensor, noisy_codes: torch.Tensor, t_aug: torch.Tensor,
                         ids: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """On-manifold half of the clean-pass margin. Returns the decoder input and a [n] bool
        mask of the windows that were moved (the child metrics are split by it).

        Isotropic noise in D dimensions lands almost entirely off the code manifold, so it
        never trains the directions toward other real codes, which is where a parent's errors
        go (185k: 1 deg toward L1's error direction cut L0 word accuracy to 0.65, 1 deg of
        isotropic noise only to 0.98). For a CLEAN_NEIGHBOR_FRACTION of the noised samples
        (t_aug > 0), the code moves instead toward its nearest real code with a different
        content id (this batch plus this level's queue) by a fraction alpha <=
        CLEAN_NEIGHBOR_MAX_STEP < 0.5 of the angle between them. By the triangle inequality
        the moved point is still closer to its own code than to any code in that pool, so its
        text stays the right target. Data-defined (content ids) and the same at every level.
        The neighbour is detached; the gradient reaches only the window's own code."""
        frac = float(getattr(Config, "CLEAN_NEIGHBOR_FRACTION", 0.0))
        max_step = float(getattr(Config, "CLEAN_NEIGHBOR_MAX_STEP", 0.4))
        n = codes.shape[0]
        if frac <= 0.0 or ids is None:
            return noisy_codes, torch.zeros(n, dtype=torch.bool, device=codes.device)
        flat = F.normalize(codes.reshape(n, -1), p=2, dim=-1)
        with torch.no_grad():
            c = flat.detach().float()
            pool = torch.cat([c, self._drifting_queue.float()], dim=0)
            pool_ids = torch.cat([ids, self._drifting_queue_ids], dim=0)
            excluded = (pool_ids[None, :] == ids[:, None]) | (pool_ids[None, :] < 0)
            excluded[:, :n] |= torch.eye(n, dtype=torch.bool, device=codes.device)
            nn_sim, nn_idx = (c @ pool.t()).masked_fill(excluded, -2.0).max(dim=-1)
            use = (torch.rand(n, device=codes.device) < frac) & (t_aug > 0) & (nn_sim > -1.5)
            alpha = (max_step * torch.rand(n, device=codes.device)).to(flat.dtype)
            neighbor = pool[nn_idx].to(flat.dtype)
        moved = (self._slerp(flat, neighbor, alpha) * self.upwards_norm).view_as(codes)
        return torch.where(use.view(n, *([1] * (codes.dim() - 1))), moved, noisy_codes), use

    def _sample_clean_noise_t(self, n: int, device, dtype) -> torch.Tensor:
        """t_aug for the clean pass: log-uniform in CLEAN_NOISE_T_RANGE, and exactly 0 for a
        CLEAN_NOISE_EXACT_FRACTION of the samples (see Config)."""
        lo, hi = getattr(Config, "CLEAN_NOISE_T_RANGE", [0.0, 0.0])
        if hi <= 0.0 or lo <= 0.0:
            return torch.zeros(n, device=device, dtype=dtype)
        u = torch.rand(n, device=device)
        t = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        exact = torch.rand(n, device=device) < float(getattr(Config, "CLEAN_NOISE_EXACT_FRACTION", 0.0))
        return torch.where(exact, torch.zeros_like(t), t).to(dtype)

    @torch.no_grad()
    def _code_diagnostics(self, clean_compressed: torch.Tensor, input_sequence: torch.Tensor,
                          is_real_label: torch.Tensor, token_ids: Optional[torch.Tensor]) -> dict:
        """No-grad health metrics of this level's code space (logged every
        DIAGNOSTICS_EVERY_N_STEPS): effective dimensionality, nearest-neighbour angle, and
        how much of the decode survives 0.23 degrees of isotropic noise at label t=0."""
        out = {}
        n = clean_compressed.shape[0]
        if n < 4:
            return out
        z = F.normalize(clean_compressed.reshape(n, -1).float(), p=2, dim=-1)
        zc = z - z.mean(0, keepdim=True)
        ev = torch.linalg.eigvalsh(zc @ zc.t()).clamp_min(0)
        out["metric_code_participation_ratio"] = (ev.sum() ** 2 / (ev.pow(2).sum() + 1e-12)).detach()
        sim = z @ z.t()
        sim.fill_diagonal_(-2.0)
        nn_cos = sim.max(-1).values.clamp(-1.0, 1.0)
        out["metric_code_nn_angle_deg"] = torch.rad2deg(torch.acos(nn_cos)).median().detach()
        k = min(64, n)
        idx = torch.randperm(n, device=clean_compressed.device)[:k]
        codes = clean_compressed[idx]
        zeros = torch.zeros(k, device=codes.device, dtype=codes.dtype)
        exact, exact_real = self.compressed_to_denoised(codes, zeros)
        # Round trip: the angle between a real code and the code of its own decode (what the
        # samplers and ar_generate's "recompress" feed back), read at t=0 and, where the level
        # above has an AR pass, with the AR time token.
        flat = F.normalize(codes.reshape(k, -1).float(), p=2, dim=-1)
        back = F.normalize(self.compress(exact, exact_real).reshape(k, -1).float(), p=2, dim=-1)
        out["metric_roundtrip_angle_deg"] = torch.rad2deg(torch.acos((flat * back).sum(-1).clamp(-1.0, 1.0))).mean().detach()
        if getattr(self, "ar_time_token", None) is not None:
            ar_seq, ar_real = self.compressed_to_denoised(codes, zeros, time_token=self.ar_time_token)
            back = F.normalize(self.compress(ar_seq, ar_real).reshape(k, -1).float(), p=2, dim=-1)
            out["metric_roundtrip_ar_angle_deg"] = torch.rad2deg(torch.acos((flat * back).sum(-1).clamp(-1.0, 1.0))).mean().detach()
        # What a code takes from the text behind its unit: the angle between the code of a window
        # and the code of the same window with every position behind the unit (existence <= 0.5)
        # holding another window's content, the existences unchanged.
        window, window_real = input_sequence[idx], is_real_label[idx]
        behind = (window_real <= 0.5).unsqueeze(-1)
        if bool(behind.any()) and k > 1:
            own = F.normalize(self.compress(window, window_real).reshape(k, -1).float(), p=2, dim=-1)
            swapped = torch.where(behind, window.roll(1, dims=0), window)
            other = F.normalize(self.compress(swapped, window_real).reshape(k, -1).float(), p=2, dim=-1)
            out["metric_code_tail_dependence_deg"] = torch.rad2deg(torch.acos((own * other).sum(-1).clamp(-1.0, 1.0))).mean().detach()
            # The counterpart: the unit's own positions hold another window's content and the
            # text behind it stays. Read the two together: a code that moves far with the text
            # behind and little with its own unit describes what follows, not the unit.
            swapped = torch.where(behind, window, window.roll(1, dims=0))
            other = F.normalize(self.compress(swapped, window_real).reshape(k, -1).float(), p=2, dim=-1)
            out["metric_code_unit_dependence_deg"] = torch.rad2deg(torch.acos((own * other).sum(-1).clamp(-1.0, 1.0))).mean().detach()
        noisy_codes = self.add_noise(codes, torch.full((k,), 0.0025, device=codes.device, dtype=codes.dtype))
        noisy, _ = self.compressed_to_denoised(noisy_codes, zeros)
        owned = is_real_label[idx] > 0.5
        if self.level == 0:
            table = F.normalize(self.previous_layer.weight, p=2, dim=-1)
            ids_exact = (F.normalize(exact, p=2, dim=-1) @ table.t()).argmax(-1)
            ids_noisy = (F.normalize(noisy, p=2, dim=-1) @ table.t()).argmax(-1)
            out["metric_offmanifold_char_acc"] = (((ids_exact == ids_noisy) & owned).sum() / owned.sum().clamp_min(1)).detach()
        else:
            cos = F.cosine_similarity(exact, noisy, dim=-1)
            out["metric_offmanifold_cos"] = ((cos * owned).sum() / owned.sum().clamp_min(1)).detach()
        return out

    def _reshape_as_lower_compressed(self, codes: torch.Tensor) -> torch.Tensor:
        """View this level's child codes as the previous level's compressed prompt.

        Matches generate(): flatten, unit-normalize, scale to the lower level's
        upwards_norm, then reshape to (N, CV_{n-1}, D_{n-1}).
        """
        prev = self.previous_layer
        if prev is None:
            raise RuntimeError("cannot reshape child codes without a previous layer")
        prev_cv = Config.COMPRESSION_VECTORS[self.level - 1]
        prev_d = Config.D_MODEL[self.level - 1]
        expected = prev_cv * prev_d
        flat = codes.reshape(codes.shape[0], -1)
        if flat.shape[-1] != expected:
            raise ValueError(
                f"level {self.level} child code dim {flat.shape[-1]} != "
                f"level {self.level - 1} compressed dim {expected}"
            )
        flat = F.normalize(flat, p=2, dim=-1) * prev.upwards_norm
        return flat.view(codes.shape[0], prev_cv, prev_d)

    def calculate_interface_consistency_loss(
        self,
        predicted_lower_codes: torch.Tensor,
        target_lower_codes: torch.Tensor,
        position_weights: torch.Tensor,
        bank: Optional[dict] = None,
        displaced: Optional[torch.Tensor] = None,
        from_ar: bool = False,
        train_child: bool = True,
        train_parent: bool = True,
        child_time_token: Optional[torch.Tensor] = None,
        use_lower_share_weight: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Make this level's predicted child codes decode like the real child codes.

        from_ar: the predicted codes come from the AR pass (calculate_ar_losses). The level
        below then decodes them with its ar_time_token in the time slot; the decode of the true
        code (the teacher) is the ordinary one at t=0. Everything else is the same rule.

        One hop only: level n's predicted child codes are decoded by level n-1 exactly as
        generation decodes them (t=0), and the decode is scored with level n-1's OWN
        reconstruction scoring against the decode of the paired true child code (the
        teacher, no grad): character CE over the char table when level n-1 is 0, CE over a
        vocabulary of real level n-2 codes otherwise. Two terms:
        - parent term: the child decoder is frozen, so this gradient reaches only level n
          (choosing content is the parent's job); each sample is weighted by p, the parent's
          probability of the true child under the child-code bank (same logit as the
          reconstruction), so it refines correct picks;
        - child term: level n is detached and the child learns to read level n's actual
          near-misses, only on slots where level n picked the right content (its nearest
          real child code has the true content id), so the child is never taught to read
          one text's code as another's.
        Positions are sampled by this level's inferred existence, i.e. the children
        generation keeps.
        displaced: [windows] bool, the windows whose clean-pass input _neighbor_margin moved
        toward another code. The metrics (child accuracy, p, right_pick) are logged for the
        other windows, the generation case, and with a "_displaced" suffix for these.
        Also returns, in metrics, the unweighted losses (p and right_pick replaced by 1) under
        "progress_interface_*" for loss/progress; training_forward takes them out.
        """
        metrics = {}
        if self.level == 0:
            zero = predicted_lower_codes.new_zeros(())
            return zero, zero, metrics

        flat_weights = position_weights.detach().reshape(-1).float().clamp_min(0.0)
        valid_count = int((flat_weights > Config.EPS).sum().item())
        if valid_count == 0:
            zero = predicted_lower_codes.new_zeros(())
            return zero, zero, metrics

        num_samples = min(int(Config.INTERFACE_CONSISTENCY_SAMPLES), valid_count)
        sample_probs = flat_weights / flat_weights.sum().clamp_min(Config.EPS)
        sample_indices = torch.multinomial(sample_probs, num_samples, replacement=False)
        if displaced is not None:
            sample_displaced = displaced.reshape(-1)[sample_indices // position_weights.shape[1]]
        else:
            sample_displaced = torch.zeros(num_samples, dtype=torch.bool, device=sample_indices.device)
        groups = (("", ~sample_displaced), ("_displaced", sample_displaced))

        lower = self.previous_layer
        child_dim = predicted_lower_codes.shape[-1]          # k * d_model: one whole child code
        predicted_flat = predicted_lower_codes.reshape(-1, child_dim)[sample_indices]
        target = target_lower_codes.detach().reshape(-1, child_dim)[sample_indices]
        predicted = self._reshape_as_lower_compressed(predicted_flat)
        target = self._reshape_as_lower_compressed(target)
        t0 = torch.zeros(num_samples, device=predicted.device, dtype=predicted.dtype)

        # p: the parent's probability of the true child (C4b), entries of the same content id
        # merged; 0 for slots without a valid target id. right_pick: the parent's nearest real
        # child code has the true content id, i.e. it chose the right content. No gradient.
        with torch.no_grad():
            if bank is not None and bank["codes"].shape[0] > 0:
                tgt_ids = bank["target_ids"].reshape(-1)[sample_indices]
                pred_n = F.normalize(predicted_flat.detach().float(), p=2, dim=-1)
                cos_bank = pred_n @ bank["codes"].t()
                empty = bank["ids"][None, :] < 0                  # unfilled queue slots
                logits = 2 * torch.atanh(cos_bank.clamp(-1 + 1e-6, 1 - 1e-6)).masked_fill(empty, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                same = (bank["ids"][None, :] == tgt_ids[:, None]) & (tgt_ids[:, None] >= 0)
                p = (probs * same.to(probs.dtype)).sum(-1).clamp(0.0, 1.0)
                nearest = cos_bank.masked_fill(empty, -2.0).argmax(-1)
                right_pick = ((bank["ids"][nearest] == tgt_ids) & (tgt_ids >= 0)).to(p.dtype)
                if "target_bank_row" in bank:
                    tgt_bank_row = bank["target_bank_row"].reshape(-1)[sample_indices]
                    exact_occ = (nearest == tgt_bank_row) & (tgt_bank_row >= 0) & (right_pick > 0.5)
                else:
                    exact_occ = right_pick > 0.5
            else:
                p = torch.ones(num_samples, device=predicted.device)
                right_pick = torch.ones(num_samples, device=predicted.device)
                nearest = None
                exact_occ = torch.ones(num_samples, dtype=torch.bool, device=predicted.device)
            for suffix, m in groups:
                if bool(m.any()):
                    metrics["metric_interface_p" + suffix] = p[m].mean().detach()
                    metrics["metric_interface_right_pick" + suffix] = right_pick[m].mean().detach()

        ar_token = lower.ar_time_token if from_ar else child_time_token
        with torch.no_grad():
            teacher_sequence, teacher_real = lower.compressed_to_denoised(target, t0, self_cond=None)
        if from_ar and lower.ar_time_token is not None:
            # AR_DECODE_PASSES: the level below decodes the predicted code in that many passes
            # (lower.ar_decode_passes), every pass scored like the single one.
            n_pass = max(1, int(self._level_setting("AR_DECODE_PASSES", 1) or 1))
            # Parent term (C4a, C4b): the child is frozen, so this gradient reaches only this
            # level, through every pass and the compress between them.
            with _frozen_parameters(lower):
                student_passes, estimates = lower.ar_decode_passes(
                    predicted, n_pass, through_estimate=True, return_estimates=True)
            # The child term decodes the same values again (its gradient goes into the child, not
            # into this level): the codes between its passes are the ones just computed.
            if train_child:
                child_passes = lower.ar_decode_passes(predicted.detach(), n_pass, handed=[e.detach() for e in estimates])
            else:
                child_passes = [(s.detach(), r.detach()) for s, r in student_passes]
        elif not train_parent:
            if train_child:
                child_passes = [lower.compressed_to_denoised(predicted.detach(), t0, self_cond=None, time_token=ar_token)]
            else:
                with torch.no_grad():
                    child_passes = [lower.compressed_to_denoised(predicted.detach(), t0, self_cond=None, time_token=ar_token)]
            student_passes = [(s.detach(), r.detach()) for s, r in child_passes]
        else:
            # Parent term (C4a, C4b): the child is frozen, so this gradient reaches only this level.
            with _frozen_parameters(lower):
                student_passes = [lower.compressed_to_denoised(predicted, t0, self_cond=None, time_token=ar_token)]
            # Child term: the child learns to read this level's actual near-misses as the true
            # child, but only on slots where this level picked the right content, so it is never
            # taught to read one text's code as another text. This level is detached here. At 185k
            # 97% of the children L0 misread were such near-misses (the parent's prediction was
            # closest to the right code, ~1.5 deg away), and L0 was far more fragile along these
            # directions than along random ones (word acc 0.65 vs 0.98 at 1 deg).
            if train_child:
                child_passes = [lower.compressed_to_denoised(predicted.detach(), t0, self_cond=None, time_token=ar_token)]
            else:
                child_passes = [(s.detach(), r.detach()) for s, r in student_passes]
        n_pass = len(student_passes)
        student_sequence, student_real = student_passes[0]

        # What the child is trained to read a predicted code as, and on which slots.
        # Default: the true child, on right picks only (see the child term above).
        # AR_SNAP_TARGET (from_ar): the child the predicted code is CLOSEST to in the bank, on
        # every slot: on a right pick that is the true child's own code (the same target as
        # before), otherwise the nearest bank code, decoded by the same teacher. The child learns
        # to take a code that lies between units to the nearest one (a unit that exists), and
        # still never reads a code as a text it does not point at. Which unit is nearest is this
        # level's business: the AR loss and the parent term train that.
        snap = bool(from_ar and getattr(Config, "AR_SNAP_TARGET", False) and nearest is not None)
        child_teacher_sequence, child_teacher_real, child_weight = teacher_sequence, teacher_real, right_pick
        if snap:
            with torch.no_grad():
                picked = self._reshape_as_lower_compressed(bank["codes"][nearest].to(target.dtype))
                picked = torch.where(right_pick.bool().view(-1, 1, 1), target, picked)
                child_teacher_sequence, child_teacher_real = lower.compressed_to_denoised(picked, t0, self_cond=None)
                child_weight = torch.ones_like(right_pick)

        # Content weight: the teacher's existence on the positions generation keeps.
        keep = (teacher_real > 0.1).to(teacher_real.dtype)
        content_weight = teacher_real * keep
        child_keep = (child_teacher_real > 0.1).to(child_teacher_real.dtype)
        child_content_weight = child_teacher_real * child_keep
        if (use_lower_share_weight and not snap and bank is not None
                and "lower_share" in bank and "lower_owned_len" in bank):
            with torch.no_grad():
                low_share = bank["lower_share"].reshape(-1, bank["lower_share"].shape[-1])[sample_indices].to(child_teacher_real.dtype)
                low_owned = bank["lower_owned_len"].reshape(-1)[sample_indices]
                tok_idx = torch.arange(low_share.shape[1], device=low_share.device).unsqueeze(0)
                in_owned_tok = tok_idx < low_owned.unsqueeze(1)
                allow_pos = in_owned_tok | exact_occ.unsqueeze(1)
                child_content_weight = low_share * allow_pos.to(low_share.dtype)
                for suffix, m in groups:
                    if bool(m.any()):
                        metrics["metric_interface_exact_occ" + suffix] = exact_occ[m].float().mean().detach()
                        cw_m = child_content_weight[m]
                        tail_m = (~in_owned_tok[m]).to(cw_m.dtype)
                        metrics["metric_interface_tail_eligible_share" + suffix] = (
                            (cw_m * tail_m).sum() / cw_m.sum().clamp_min(Config.EPS)
                        ).detach()
        final_sequence, final_real = child_passes[-1][0].detach(), child_passes[-1][1].detach()
        if lower.level == 0:
            table = F.normalize(lower.previous_layer.weight.detach(), p=2, dim=-1)
            teacher_cos = F.normalize(teacher_sequence, p=2, dim=-1) @ table.t()
            teacher_ids = teacher_cos.argmax(-1)
            child_teacher_cos = teacher_cos if not snap else F.normalize(child_teacher_sequence, p=2, dim=-1) @ table.t()
            child_teacher_ids = child_teacher_cos.argmax(-1)
            sequence_loss = None
            for (student_i, _), (child_i, _) in zip(student_passes, child_passes):
                term = predicted.new_zeros(())
                if train_parent:
                    parent_loss, _ = calculate_token_loss(
                        teacher_ids, student_i, content_weight, lower.previous_layer, detach_table=True,
                        sample_weight=p)
                    term = term + parent_loss
                if train_child:
                    child_loss, _ = calculate_token_loss(
                        child_teacher_ids, child_i, child_content_weight, lower.previous_layer, detach_table=True,
                        sample_weight=child_weight)
                    term = term + child_loss
                sequence_loss = term if sequence_loss is None else sequence_loss + term
            sequence_loss = sequence_loss / n_pass
            with torch.no_grad():
                progress_sequence = sum(
                    (calculate_token_loss(teacher_ids, student_i.detach(), content_weight,
                                          lower.previous_layer, detach_table=True)[0] if train_parent else predicted.new_zeros(()))
                    + (calculate_token_loss(child_teacher_ids, child_i.detach(), child_content_weight,
                                            lower.previous_layer, detach_table=True)[0] if train_child else 0.0)
                    for (student_i, _), (child_i, _) in zip(student_passes, child_passes)) / n_pass
                # Measured only where the teacher decode is confident (char prob >= 0.5 under
                # the loss's 2*atanh(cos) logits): while level 0 still decodes every code to
                # the same characters, student and teacher would agree trivially.
                teacher_prob = torch.softmax(2 * torch.atanh(teacher_cos.clamp(-1 + 1e-6, 1 - 1e-6)), -1).amax(-1)
                kept = keep.bool() & (teacher_prob >= 0.5)
                student_ids = (F.normalize(student_sequence.detach(), p=2, dim=-1) @ table.t()).argmax(-1)
                correct = (student_ids == teacher_ids) & kept
                words = kept.any(-1) & (kept == keep.bool()).all(-1)   # every kept char confident
                # A word is right when the student writes the teacher's characters AND stops where
                # the teacher stops: both decodes are read at their own length (existence > 0.1,
                # the cut generation uses), so "cats" for "cat" is wrong.
                same_length = ((student_real > 0.1) == keep.bool()).all(-1)
                bytes_ok = ((student_ids == teacher_ids) | ~kept).all(-1)
                word_ok = bytes_ok & same_length
                keep05 = teacher_real > 0.5
                kept05 = keep05 & (teacher_prob >= 0.5)
                words05 = kept05.any(-1) & (kept05 == keep05).all(-1)
                same_length05 = ((student_real > 0.5) == keep05).all(-1)
                bytes_ok05 = ((student_ids == teacher_ids) | ~kept05).all(-1)
                word_ok05 = bytes_ok05 & same_length05
                for suffix, m in groups:
                    kept_m = kept & m[:, None]
                    if bool(kept_m.any()):
                        metrics["metric_child_char_acc" + suffix] = (correct[m].sum() / kept_m.sum()).detach()
                    words_m = words & m
                    if bool(words_m.any()):
                        metrics["metric_child_word_acc" + suffix] = word_ok[words_m].float().mean().detach()
                    words05_m = words05 & m & (right_pick > 0.5)
                    if bool(words05_m.any()):
                        metrics["metric_child_word_acc_cut05" + suffix] = word_ok05[words05_m].float().mean().detach()
                        metrics["metric_child_bytes_acc_cut05" + suffix] = bytes_ok05[words05_m].float().mean().detach()
                    rp_m = m & (right_pick > 0.5)
                    if bool(rp_m.any()):
                        stop_err05 = ((student_real > 0.5).sum(-1) - keep05.sum(-1)).abs().float()
                        metrics["metric_child_stop_err_cut05" + suffix] = stop_err05[rp_m].mean().detach()
                    # The share of the teacher's words the confidence filter admits to the word metric.
                    has_word = keep.bool().any(-1) & m
                    if bool(has_word.any()):
                        metrics["metric_child_word_admitted" + suffix] = (words_m.sum() / has_word.sum()).float().detach()
                # Text behind the unit: the 1st and 3rd character after the teacher's unit, where
                # the teacher decode is confident there. Inside the unit a predicted code can be
                # right by carrying what the code before it already held; behind it, it must say
                # what comes next.
                n_keep = keep.bool().sum(-1)
                L_t = keep.shape[1]
                rows_t = torch.arange(num_samples, device=keep.device)
                for name, off in (("1", 0), ("3", 2)):
                    at = (n_keep + off).clamp(max=L_t - 1)
                    ok_t = (n_keep > 0) & (n_keep + off < L_t) & (teacher_prob[rows_t, at] >= 0.5)
                    hit_t = student_ids[rows_t, at] == teacher_ids[rows_t, at]
                    for suffix, m in groups:
                        ok_m = ok_t & m
                        if bool(ok_m.any()):
                            metrics["metric_child_tail_char_acc_" + name + suffix] = ((hit_t & ok_m).sum() / ok_m.sum()).float().detach()
                if n_pass > 1 or snap:
                    # The last pass, what ar_generate hands on: against the true child (as the
                    # first pass above), and against the child the predicted code was closest to
                    # ("snap": did the decode land on the unit the code pointed at; "_wrong_pick":
                    # on the slots where that unit is not the true one).
                    final_ids = (F.normalize(final_sequence, p=2, dim=-1) @ table.t()).argmax(-1)
                    final_stop = final_real > 0.1
                    if n_pass > 1:
                        if bool(kept.any()):
                            metrics["metric_child_char_acc_final"] = (((final_ids == teacher_ids) & kept).sum() / kept.sum()).float().detach()
                        final_ok = ((final_ids == teacher_ids) | ~kept).all(-1) & (final_stop == keep.bool()).all(-1)
                        if bool(words.any()):
                            metrics["metric_child_word_acc_final"] = final_ok[words].float().mean().detach()
                    if snap:
                        pick_prob = torch.softmax(2 * torch.atanh(child_teacher_cos.clamp(-1 + 1e-6, 1 - 1e-6)), -1).amax(-1)
                        pick_kept = child_keep.bool() & (pick_prob >= 0.5)
                        pick_words = pick_kept.any(-1) & (pick_kept == child_keep.bool()).all(-1)
                        snapped = ((final_ids == child_teacher_ids) | ~pick_kept).all(-1) & (final_stop == child_keep.bool()).all(-1)
                        for name, rows in (("", pick_words), ("_wrong_pick", pick_words & (right_pick < 0.5))):
                            if bool(rows.any()):
                                metrics["metric_ar_snap_word_acc" + name] = snapped[rows].float().mean().detach()
        else:
            # The lower level's decodes compared per grandchild (k tokens each when lower.k > 1).
            student_list = [(seq_i, real_i) for seq_i, real_i in student_passes]
            child_list = [(seq_i, real_i) for seq_i, real_i in child_passes]
            if lower.k > 1:
                student_list = [(lower.as_children(seq_i), real_i[:, ::lower.k]) for seq_i, real_i in student_list]
                child_list = [(lower.as_children(seq_i), real_i[:, ::lower.k]) for seq_i, real_i in child_list]
                teacher_sequence = lower.as_children(teacher_sequence)
                content_weight = content_weight[:, ::lower.k]
                teacher_real = teacher_real[:, ::lower.k]
                child_content_weight = child_content_weight[:, ::lower.k]
                if snap:
                    child_teacher_sequence = lower.as_children(child_teacher_sequence)
                    child_teacher_real = child_teacher_real[:, ::lower.k]
                else:
                    child_teacher_sequence, child_teacher_real = teacher_sequence, teacher_real
                final_sequence, final_real = lower.as_children(final_sequence), final_real[:, ::lower.k]
            student_passes, child_passes = student_list, child_list
            student_sequence, student_real = student_passes[0]
            seq_terms, prog_terms = [], []
            for (student_i, _), (child_i, _) in zip(student_passes, child_passes):
                s_term = predicted.new_zeros(())
                p_term = predicted.new_zeros(())
                if train_parent:
                    w_par, u_par = self._interface_vocab_ce(
                        lower, student_i, teacher_sequence, content_weight, p, return_unweighted=True)
                    s_term = s_term + w_par
                    p_term = p_term + u_par
                if train_child:
                    w_ch, u_ch = self._interface_vocab_ce(
                        lower, child_i, child_teacher_sequence, child_content_weight, child_weight, return_unweighted=True)
                    s_term = s_term + w_ch
                    p_term = p_term + u_ch
                seq_terms.append(s_term)
                prog_terms.append(p_term)
            sequence_loss = sum(seq_terms) / n_pass
            with torch.no_grad():
                progress_sequence = sum(prog_terms) / n_pass
                cos = F.cosine_similarity(student_sequence.detach(), teacher_sequence, dim=-1)
                for suffix, m in groups:
                    w_m = content_weight * m[:, None].to(content_weight.dtype)
                    if bool(m.any()):
                        metrics["metric_child_cos" + suffix] = ((cos * w_m).sum() / w_m.sum().clamp_min(Config.EPS)).detach()
                metrics.update(self._interface_vocab_metrics(
                    lower, student_sequence.detach(), student_real.detach(),
                    teacher_sequence, teacher_real, right_pick, groups,
                ))
                if n_pass > 1:
                    final_cos = F.cosine_similarity(final_sequence, teacher_sequence, dim=-1)
                    metrics["metric_child_cos_final"] = ((final_cos * content_weight).sum() / content_weight.sum().clamp_min(Config.EPS)).detach()
                if snap:
                    # The last pass against the decode of the child the predicted code was closest to.
                    snap_cos = F.cosine_similarity(final_sequence, child_teacher_sequence, dim=-1)
                    metrics["metric_ar_snap_cos"] = ((snap_cos * child_content_weight).sum() / child_content_weight.sum().clamp_min(Config.EPS)).detach()
                    wrong_w = child_content_weight * (right_pick < 0.5)[:, None].to(child_content_weight.dtype)
                    if bool((wrong_w > 0).any()):
                        metrics["metric_ar_snap_cos_wrong_pick"] = ((snap_cos * wrong_w).sum() / wrong_w.sum().clamp_min(Config.EPS)).detach()

        def existence_kl(real, toward):
            prob = real.clamp(Config.EPS, 1.0 - Config.EPS)
            toward = toward.clamp(Config.EPS, 1.0 - Config.EPS)
            kl = bce(prob, toward, reduction="none") - bce(toward, toward, reduction="none")
            return kl[:, 1:].mean(-1)

        existence_loss = sum(
            ((existence_kl(student_real_i, teacher_real) * p).mean() if train_parent else predicted.new_zeros(()))
            + ((existence_kl(child_real_i, child_teacher_real) * child_weight).mean() if train_child else 0.0)
            for (_, student_real_i), (_, child_real_i) in zip(student_passes, child_passes)) / n_pass
        with torch.no_grad():
            metrics["progress_interface_sequence_loss"] = progress_sequence.detach()
            metrics["progress_interface_existence_loss"] = (sum(
                (existence_kl(student_real_i.detach(), teacher_real).mean() if train_parent else predicted.new_zeros(()))
                + (existence_kl(child_real_i.detach(), child_teacher_real).mean() if train_child else 0.0)
                for (_, student_real_i), (_, child_real_i) in zip(student_passes, child_passes)) / n_pass).detach()
        return sequence_loss, existence_loss, metrics

    @staticmethod
    def _interface_vocab_ce(lower, student_sequence: torch.Tensor, teacher_sequence: torch.Tensor,
                            content_weight: torch.Tensor, p: torch.Tensor,
                            return_unweighted: bool = False):
        """Interface scoring when the child level is >= 1 (C4c): CE of the student decode over a
        vocabulary of real grandchild codes, with entries of the same content id merged into
        one class; the class is the one the teacher decode lands on. Mirrors the level-0
        branch (argmax character, then CE over the whole char table)."""
        V = lower._last_doc_codes
        V_ids = lower._last_doc_ids
        grand = lower.previous_layer
        if V is None or V_ids is None:
            z = student_sequence.sum() * 0.0
            return (z, z.detach()) if return_unweighted else z
        if grand is not None and getattr(grand, "_drifting_queue_ids", None) is not None:
            # Whole queue buffer; unfilled slots have id -1 and are masked below (a slice by
            # the fill count would recompile under torch.compile every step until it is full).
            V = torch.cat([V, grand._drifting_queue.to(V.dtype)], dim=0)
            V_ids = torch.cat([V_ids, grand._drifting_queue_ids], dim=0)
        if V.shape[0] == 0:
            z = student_sequence.sum() * 0.0
            return (z, z.detach()) if return_unweighted else z
        n, L, D = student_sequence.shape
        V = F.normalize(V.detach().float(), p=2, dim=-1)
        empty = V_ids[None, :] < 0
        with torch.no_grad():
            t_n = F.normalize(teacher_sequence.reshape(n * L, D).float(), p=2, dim=-1)
            teacher_class = V_ids[(t_n @ V.t()).masked_fill(empty, -2.0).argmax(-1)]
            same = V_ids[None, :] == teacher_class[:, None]
            valid = teacher_class >= 0
        s_n = F.normalize(student_sequence.reshape(n * L, D).float(), p=2, dim=-1)
        logits = 2 * torch.atanh((s_n @ V.t()).clamp(-1 + 1e-6, 1 - 1e-6)).masked_fill(empty, float("-inf"))
        ce = torch.logsumexp(logits, dim=-1) - torch.logsumexp(logits.masked_fill(~same, float("-inf")), dim=-1)
        ce = torch.where(valid, ce, torch.zeros_like(ce)).reshape(n, L)
        w = content_weight * valid.reshape(n, L).to(content_weight.dtype)
        denom = content_weight.sum().clamp_min(Config.EPS)
        weighted = (ce * w * p[:, None]).sum() / denom
        if return_unweighted:
            return weighted, (ce.detach() * w).sum() / denom
        return weighted

    @staticmethod
    @torch.no_grad()
    def _interface_vocab_metrics(lower, student_sequence: torch.Tensor, student_real: torch.Tensor,
                                 teacher_sequence: torch.Tensor, teacher_real: torch.Tensor,
                                 right_pick: torch.Tensor, groups) -> dict:
        """Upper-interface (lower.level >= 1) grandchild class, unit, stop, and continuation-tail
        agreement diagnostics mirroring the level-0 character/word/tail diagnostics."""
        out = {}
        V = lower._last_doc_codes
        V_ids = lower._last_doc_ids
        grand = lower.previous_layer
        if V is None or V_ids is None:
            return out
        if grand is not None and getattr(grand, "_drifting_queue_ids", None) is not None:
            V = torch.cat([V, grand._drifting_queue.to(V.dtype)], dim=0)
            V_ids = torch.cat([V_ids, grand._drifting_queue_ids], dim=0)
        if V.shape[0] == 0 or not bool((V_ids >= 0).any()):
            return out
        n, L, D = student_sequence.shape
        V = F.normalize(V.detach().float(), p=2, dim=-1)
        empty = V_ids[None, :] < 0
        t_n = F.normalize(teacher_sequence.reshape(n * L, D).float(), p=2, dim=-1)
        t_cos = t_n @ V.t()
        teacher_ids = V_ids[t_cos.masked_fill(empty, -2.0).argmax(-1)]
        t_logits = 2 * torch.atanh(t_cos.clamp(-1 + 1e-6, 1 - 1e-6)).masked_fill(empty, float("-inf"))
        t_probs = torch.softmax(t_logits, dim=-1)
        same_t = (V_ids[None, :] == teacher_ids[:, None]) & (teacher_ids[:, None] >= 0)
        teacher_prob = (t_probs * same_t.to(t_probs.dtype)).sum(-1).reshape(n, L)
        teacher_ids = teacher_ids.reshape(n, L)

        s_n = F.normalize(student_sequence.reshape(n * L, D).float(), p=2, dim=-1)
        student_ids = V_ids[(s_n @ V.t()).masked_fill(empty, -2.0).argmax(-1)].reshape(n, L)

        keep_b = teacher_real > 0.1
        conf_t = (teacher_ids >= 0) & (teacher_prob >= 0.5)
        kept = keep_b & conf_t
        correct = (student_ids == teacher_ids) & kept
        units = kept.any(-1) & (kept == keep_b).all(-1)
        same_length = ((student_real > 0.1) == keep_b).all(-1)
        unit_ok = ((student_ids == teacher_ids) | ~kept).all(-1) & same_length

        keep05 = teacher_real > 0.5
        kept05 = keep05 & conf_t
        units05 = kept05.any(-1) & (kept05 == keep05).all(-1)
        same_length05 = ((student_real > 0.5) == keep05).all(-1)
        items_ok05 = ((student_ids == teacher_ids) | ~kept05).all(-1)
        unit_ok05 = items_ok05 & same_length05
        stop_err05 = ((student_real > 0.5).sum(-1) - keep05.sum(-1)).abs().float()

        for suffix, m in groups:
            kept_m = kept & m[:, None]
            if bool(kept_m.any()):
                out["metric_child_item_acc" + suffix] = (correct[m].sum() / kept_m.sum()).float().detach()
            units_m = units & m
            if bool(units_m.any()):
                out["metric_child_unit_acc" + suffix] = unit_ok[units_m].float().mean().detach()
            units05_m = units05 & m & (right_pick > 0.5)
            if bool(units05_m.any()):
                out["metric_child_unit_acc_cut05" + suffix] = unit_ok05[units05_m].float().mean().detach()
                out["metric_child_items_acc_cut05" + suffix] = items_ok05[units05_m].float().mean().detach()
            rp_m = m & (right_pick > 0.5)
            if bool(rp_m.any()):
                out["metric_child_stop_err_cut05" + suffix] = stop_err05[rp_m].mean().detach()
            has_unit = keep_b.any(-1) & m
            if bool(has_unit.any()):
                out["metric_child_unit_admitted" + suffix] = (units_m.sum() / has_unit.sum()).float().detach()

        n_keep = keep_b.sum(-1)
        rows_t = torch.arange(n, device=keep_b.device)
        for name, off in (("1", 0), ("3", 2)):
            at = (n_keep + off).clamp(max=L - 1)
            ok_t = (n_keep > 0) & (n_keep + off < L) & conf_t[rows_t, at]
            hit_t = student_ids[rows_t, at] == teacher_ids[rows_t, at]
            for suffix, m in groups:
                ok_m = ok_t & m
                if bool(ok_m.any()):
                    out["metric_child_tail_acc_" + name + suffix] = ((hit_t & ok_m).sum() / ok_m.sum()).float().detach()
        return out

    @torch._dynamo.disable(recursive=False)
    def calculate_terminal_interface_loss(
        self,
        denoised_dirty: torch.Tensor,
        is_real_inferred_dirty: torch.Tensor,
        t_dirty: torch.Tensor,
        input_sequence: torch.Tensor,
        bank: Optional[dict],
        child_time_token: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Train the child level's t=0 reader (with child_time_token when provided) on detached
        terminal parent emissions from low-noise dirty windows (t_dirty <= TERMINAL_INTERFACE_MAX_T),
        simulating generate()'s exact terminal exit: (optional _refine_children) -> compress ->
        compressed_to_denoised(t=0, self_cond=None), strictly gated by right_pick == 1 after exit."""
        zero = denoised_dirty.new_zeros(())
        if child_time_token is not None:
            zero = zero + child_time_token.sum() * 0.0
        if self.level == 0 or denoised_dirty.shape[0] == 0:
            return zero, zero, {}
        max_win = max(1, int(self._level_setting("TERMINAL_INTERFACE_WINDOWS", 32) or 32))
        max_t = float(self._level_setting("TERMINAL_INTERFACE_MAX_T", 0.20) or 0.20)
        k_win = min(max_win, int(denoised_dirty.shape[0]))
        with torch.no_grad():
            win_idx = torch.topk(-t_dirty.detach().float(), k=k_win).indices
            in_zone = (t_dirty.detach()[win_idx] <= max_t).to(is_real_inferred_dirty.dtype)
            if not bool((in_zone > 0).any()):
                return zero, zero, {}
            sub_den = denoised_dirty.detach()[win_idx]
            sub_isr = is_real_inferred_dirty.detach()[win_idx]
            refine_below = float(self._level_setting("SAMPLE_CHILD_REFINE_BELOW_T", 0.0) or 0.0)
            refine_t = float(self._level_setting("SAMPLE_CHILD_REFINE_T", 0.35) or 0.0)
            refine_steps = int(self._level_setting("SAMPLE_CHILD_REFINE_STEPS", 4) or 0)
            gen_cut = float(getattr(Config, "GENERATION_EXISTENCE_CUTOFF", 0.5))
            if self.level > 0 and self.k == 1 and refine_below > 0.0 and refine_t > 0.0 and refine_steps > 0:
                sub_den = self._refine_children(sub_den, sub_isr, refine_t, refine_steps, gen_cut)
            x1_sub = self.compress(sub_den, sub_isr)
            t0_sub = torch.zeros(k_win, device=x1_sub.device, dtype=x1_sub.dtype)
            emitted_den, emitted_isr = self.compressed_to_denoised(x1_sub, t0_sub, self_cond=None)
            pred_children = self.as_children(emitted_den)
            true_children = self.as_children(input_sequence[win_idx].detach())
            real_rows = (true_children.abs().sum(-1) > 0).to(emitted_isr.dtype)
            emitted_child_isr = emitted_isr[:, ::self.k].detach()
            pos_weights = (emitted_child_isr > 0.1).to(emitted_isr.dtype) * emitted_child_isr * real_rows * in_zone.unsqueeze(1)
            sub_bank = None
            if bank is not None:
                sub_bank = {
                    "codes": bank["codes"],
                    "ids": bank["ids"],
                    "target_ids": bank["target_ids"][win_idx],
                }
                if "target_bank_row" in bank:
                    sub_bank["target_bank_row"] = bank["target_bank_row"][win_idx]
                    sub_bank["lower_share"] = bank["lower_share"][win_idx]
                    sub_bank["lower_owned_len"] = bank["lower_owned_len"][win_idx]
        use_low_share = bool(getattr(Config, "TERMINAL_LOWER_SHARE_WEIGHT", False))
        seq_loss, ex_loss, raw_metrics = self.calculate_interface_consistency_loss(
            pred_children,
            true_children,
            pos_weights,
            bank=sub_bank,
            displaced=None,
            from_ar=False,
            train_child=True,
            train_parent=False,
            child_time_token=child_time_token,
            use_lower_share_weight=use_low_share,
        )
        if child_time_token is not None:
            seq_loss = seq_loss + child_time_token.sum() * 0.0
        out_metrics = {}
        for mk, mv in raw_metrics.items():
            if mk.startswith("metric_"):
                out_metrics["metric_terminal_" + mk[len("metric_"):]] = mv
        return seq_loss, ex_loss, out_metrics

    @contextlib.contextmanager
    def _aux_random_stream(self):
        """The auxiliary decoder rows draw from a random stream of their own, keyed by the seed,
        the level, the rank, the training step and the microbatch inside the step (gradient
        accumulation: each microbatch its own draws): a restored run draws what the uninterrupted
        one would. The main stream (CPU and this rank's GPU) is put back exactly as it was, so a
        run with the rows on makes every other draw as a run without them does.

        The key is read here and nowhere counted: a level-wide gradient checkpoint
        (GRADIENT_CHECKPOINT_SCOPE "all" / "levels") runs this forward a second time in the
        backward pass, and both runs must draw the same rows. It is whatever the caller set
        before the forward, unchanged until the backward is done."""
        device = self.null_self_cond.device
        on_cuda = device.type == "cuda"
        main_cpu = torch.get_rng_state()
        main_cuda = torch.cuda.get_rng_state(device) if on_cuda else None
        step = 0 if self.aux_step is None else int(self.aux_step)
        rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
        key = (int(getattr(Config, "AUX_DECODE_SEED", 0) or 0) * 2654435761 + step * 1000003
               + int(self.aux_micro) * 15485863 + (self.level + 1) * 7919 + rank * 104729) % (2 ** 63 - 1)
        try:
            torch.manual_seed(key)
            yield
        finally:
            torch.set_rng_state(main_cpu)
            if on_cuda:
                torch.cuda.set_rng_state(main_cuda, device)

    @torch.no_grad()
    def _identifiability_rows(self, estimate: torch.Tensor, rows: torch.Tensor, codes: torch.Tensor,
                              ids: torch.Tensor) -> torch.Tensor:
        """_identifiability for the estimates of the windows `rows` only [n], scored against the
        reference pool of the ordinary passes: the window's own clean code and IDENTIFIABILITY_POOL
        - 1 codes drawn from ALL of the batch's clean `codes` [windows], same content counted as
        the same source. (Scored among the few rows themselves the gate would be near 1 whatever
        the estimate says: with one row it is 1.)"""
        n, m = estimate.shape[0], codes.shape[0]
        e = F.normalize(estimate.reshape(n, -1).float(), p=2, dim=-1)
        c = F.normalize(codes.reshape(m, -1).float(), p=2, dim=-1)
        pools, level = getattr(Config, "IDENTIFIABILITY_POOL", None), getattr(self, "level", None)
        pool = pools[level] if pools is not None and level is not None and level < len(pools) else None
        if pool is None or int(pool) <= 0 or m <= int(pool):
            idx = torch.arange(m, device=e.device)
        else:
            idx = torch.randperm(m, device=e.device)[:int(pool) - 1]
        own = 2 * torch.atanh((e * c[rows]).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
        others = 2 * torch.atanh((e @ c[idx].t()).clamp(-1 + 1e-6, 1 - 1e-6))
        others = others.masked_fill(idx[None, :] == rows[:, None], float("-inf"))   # own code drawn: count it once
        probs = torch.softmax(torch.cat([own[:, None], others], dim=-1), dim=-1)
        own_ids = ids[rows]
        same_source = (ids[idx][None, :] == own_ids[:, None]) & (own_ids[:, None] >= 0)
        return (probs[:, 0] + (probs[:, 1:] * same_source.to(probs.dtype)).sum(-1)).clamp(0.0, 1.0)

    @staticmethod
    @torch.no_grad()
    def _aux_first_tie_base(code: torch.Tensor, edit: torch.Tensor, own_ids: torch.Tensor,
                            pool: torch.Tensor, pool_ids: torch.Tensor):
        """A point between a window's code and the code of the same window with one item changed,
        drawn uniformly on the arc from the code up to the first tie.

        code, edit [n, dim] unit vectors; pool [m, dim] unit vectors, the codes seen in this batch
        and in the queue, with their content ids pool_ids (-1 = empty). With h the unit tangent at
        the code toward the edit, the point a radians along the arc is cos(a) code + sin(a) h. It
        is as near a competitor z as the code where (1 - code.z) cos(a) = (h.z) sin(a), i.e. at
        a = atan2(1 - code.z, h.z) for h.z > 0. Competitors are the edit itself (its tie is at half
        the angle to it) and every pool code of other content. The move stops before the first
        tie, so the window's own code is the nearest one known at the drawn point, and nothing in
        the rule is a chosen number.
        Returns the unit point [n, dim], the move, the first tie, the edit's own tie (radians,
        [n] each), valid [n] (a real direction and room to move: a window tied with other content
        at its own code has none) and whether a pool code, not the edit, set the tie [n]."""
        # In float64 whatever the inputs: 1 - cos of a competitor one degree away is 1.5e-4, and a
        # float32 matmul may run in TF32 on the GPU (scripts/train.py sets matmul precision
        # "high"), ten bits of mantissa, which cannot place such a tie.
        out_dtype = code.dtype
        code = F.normalize(code.double(), p=2, dim=-1)
        edit = F.normalize(edit.double(), p=2, dim=-1)
        pool = F.normalize(pool.double(), p=2, dim=-1)
        cos_edit = (code * edit).sum(-1, keepdim=True)
        tangent = edit - cos_edit * code
        tangent_norm = tangent.norm(dim=-1, keepdim=True)
        h = tangent / tangent_norm.clamp_min(1e-300)
        tie_edit = torch.atan2((1.0 - cos_edit.squeeze(-1)).clamp_min(0.0), (h * edit).sum(-1).clamp_min(1e-300))
        code_pool = code @ pool.t()
        other = (pool_ids[None, :] != own_ids[:, None]) & (pool_ids[None, :] >= 0)
        ahead = h @ pool.t()
        tie_pool = torch.atan2((1.0 - code_pool).clamp_min(0.0), ahead.clamp_min(1e-300))
        tie_pool = torch.where(other & (ahead > 0), tie_pool, torch.full_like(tie_pool, math.pi)).amin(dim=-1)
        tie = torch.minimum(tie_edit, tie_pool)
        move = torch.rand(code.shape[0], device=code.device, dtype=code.dtype) * tie
        point = F.normalize(torch.cos(move)[:, None] * code + torch.sin(move)[:, None] * h, p=2, dim=-1)
        # other content at this very code (within a thousandth of a degree): no cell of its own
        tied = (other & ((1.0 - code_pool) < 1e-10)).any(dim=-1)
        valid = (tangent_norm.squeeze(-1) > 1e-9) & torch.isfinite(tie) & (tie > 1e-9) & ~tied
        return point.to(out_dtype), move.to(out_dtype), tie.to(out_dtype), tie_edit.to(out_dtype), valid, tie_pool < tie_edit

    def _aux_child_ce(self, predicted: torch.Tensor, rows: torch.Tensor, targets: torch.Tensor,
                      exists: torch.Tensor, source_ids: Optional[torch.Tensor],
                      fake_negatives: Optional[torch.Tensor], extra_sim: Optional[torch.Tensor],
                      noise_level: torch.Tensor, num_negatives: int = 63):
        """The reconstruction CE of calculate_reconstruction_loss for the predicted children of
        the windows `rows` only: predicted [n, slots, D] against their true children, with the
        random negatives drawn from the children of ALL windows (targets [windows, slots, D],
        detached; exists [windows, slots] their existence; source_ids as there), the fake
        negatives and extra_sim [n, slots, K] (mined neighbours). A pool made of the few rows'
        own children would be another, easier task that changes with their number.
        Returns the per-slot loss and the cosine to the true child, [n, slots] each."""
        n, slots, hidden = predicted.shape
        N = n * slots
        device = predicted.device
        own = (rows[:, None] * slots + torch.arange(slots, device=device)[None, :]).reshape(N)
        t_n = F.normalize(targets.reshape(-1, hidden), p=2, dim=-1)
        d_n = F.normalize(predicted.reshape(N, hidden), p=2, dim=-1)
        probs = exists.reshape(-1).float()
        probs = probs / (probs.sum() + Config.EPS)
        sampled = torch.multinomial(probs, N * num_negatives, replacement=True).reshape(N, num_negatives)
        if source_ids is not None:
            src = source_ids.reshape(-1).to(device)
            own_src = src[own].unsqueeze(1)

            def collisions(idx):
                return src[idx] == own_src
        else:
            def collisions(idx):
                return idx == own.unsqueeze(1)
        mask = collisions(sampled)
        for _ in range(64):
            if not bool(mask.any()):
                break
            sampled[mask] = torch.multinomial(probs, int(mask.sum().item()), replacement=True)
            mask = collisions(sampled)
        pos = (d_n * t_n[own]).sum(-1)
        neg = gathered_dot(d_n, t_n, sampled)
        if fake_negatives is not None and fake_negatives.shape[0] > 0:
            neg = torch.cat([neg, d_n @ F.normalize(fake_negatives.detach(), p=2, dim=-1).T], dim=1)
        if extra_sim is not None and extra_sim.shape[-1] > 0:
            neg = torch.cat([neg, extra_sim.reshape(N, -1).to(neg.dtype)], dim=1)
        logits = 2 * torch.atanh(torch.clamp(torch.cat([pos.unsqueeze(1), neg], dim=1), min=Config.EPS - 1, max=1 - Config.EPS))
        ce = F.cross_entropy(logits, torch.zeros(N, dtype=torch.long, device=device), reduction="none").reshape(n, slots)
        pos = pos.reshape(n, slots)
        ce = _regression_blend(ce, pos, noise_level, Config.REGRESSION_T_POWER)
        direct_w = float(getattr(Config, "DIRECT_COSINE_WEIGHT", 0.0))
        if direct_w != 0.0:
            ce = ce + direct_w * (1.0 - pos)
        return ce, pos

    def _aux_interface_parent(self, predicted: torch.Tensor, target: torch.Tensor, slot_weight: torch.Tensor,
                              reference_content: torch.Tensor, bank_codes: torch.Tensor, bank_ids: torch.Tensor,
                              target_ids: torch.Tensor, noisy: torch.Tensor):
        """The interface's parent term for the auxiliary rows: what the level below reads from the
        predicted children [n, slots, D] against what it reads from the true ones, with the level
        below frozen (calculate_interface_consistency_loss, train_parent only).

        slot_weight [n, slots]: the decode's existence on real targets times the row's gate. It
        weighs each slot's loss once, in the sequence and in the extent term, together with p (the
        probability of the true child under the bank). Up to INTERFACE_CONSISTENCY_SAMPLES slots
        all of them are scored, each multiplied by its weight. Above it the slots are drawn by
        weight WITH replacement and every draw counts alike, standing for total weight / number of
        slots: the mean over the draws estimates the same weighted mean without bias, and the
        budget goes where the weight is (most slots of a window lie beyond its extent, near weight
        0). Never drawn by weight without replacement and then counted alike: there a weight stops
        counting as soon as every slot fits, and a row gated at 0.01 weighs as one gated at 1.

        reference_content [n, slots]: each child's content at the level below, from that level's
        own window of it (its existence, summed as the content weight is); 0 = no such window,
        and the slot is not scored. The sequence term sums over the positions of a child, so a
        long child counts more than a short one, and it is divided by the reference content of
        ALL the eligible children: a number that does not depend on which of them are drawn.
        (Divided by the content of the drawn children, the scored and the drawn path estimate
        different things as soon as long and short children differ in weight.)
        Returns the two terms as weighted means over the slots, the number of candidate slots
        (the terms times slots / all slots of the level are sums over the rows' slots divided by
        the level's), and readings split by `noisy` [n], weighted as the loss is."""
        lower = self.previous_layer
        n, slots, child_dim = predicted.shape
        zero = predicted.sum() * 0.0
        reference = reference_content.reshape(-1).detach().float()
        slot_weights = slot_weight.reshape(-1).detach() * (reference > 0).to(slot_weight.dtype)
        candidates = (slot_weights > 0).nonzero(as_tuple=True)[0]
        count = int(candidates.numel())
        if count == 0:
            return zero, zero, zero.detach(), {}
        reference_per_slot = reference[candidates].sum() / count        # over ALL the eligible children
        cap = int(Config.INTERFACE_CONSISTENCY_SAMPLES)
        if count > cap:
            of_candidates = slot_weights[candidates].float()
            candidates = candidates[torch.multinomial(of_candidates, cap, replacement=True)]
            multiplier = (of_candidates.sum() / count).expand(cap).to(slot_weights.dtype)
        else:
            multiplier = slot_weights[candidates]
        picked = candidates.numel()
        reading_weight = multiplier.float()
        is_noisy = noisy[candidates // slots]
        predicted_flat = predicted.reshape(-1, child_dim)[candidates]
        student_in = self._reshape_as_lower_compressed(predicted_flat)
        teacher_in = self._reshape_as_lower_compressed(target.detach().reshape(-1, child_dim)[candidates])
        t0 = torch.zeros(picked, device=predicted.device, dtype=student_in.dtype)
        with torch.no_grad():
            ids = target_ids.reshape(-1)[candidates]
            cos_bank = F.normalize(predicted_flat.detach().float(), p=2, dim=-1) @ bank_codes.t()
            empty = bank_ids[None, :] < 0
            probs = torch.softmax(2 * torch.atanh(cos_bank.clamp(-1 + 1e-6, 1 - 1e-6)).masked_fill(empty, float("-inf")), dim=-1)
            same = (bank_ids[None, :] == ids[:, None]) & (ids[:, None] >= 0)
            p = (probs * same.to(probs.dtype)).sum(-1).clamp(0.0, 1.0)
            right_pick = ((bank_ids[cos_bank.masked_fill(empty, -2.0).argmax(-1)] == ids) & (ids >= 0)).to(p.dtype)
            teacher_sequence, teacher_real = lower.compressed_to_denoised(teacher_in, t0, self_cond=None)
        with _frozen_parameters(lower):
            student_sequence, student_real = lower.compressed_to_denoised(student_in, t0, self_cond=None)
        weight = (p * multiplier).to(student_sequence.dtype)
        content_weight = teacher_real * (teacher_real > 0.1).to(teacher_real.dtype)
        metrics = {}
        if lower.level == 0:
            table = F.normalize(lower.previous_layer.weight.detach(), p=2, dim=-1)
            teacher_ids = (F.normalize(teacher_sequence, p=2, dim=-1) @ table.t()).argmax(-1)
            sequence, _ = calculate_token_loss(teacher_ids, student_sequence, content_weight, lower.previous_layer,
                                               detach_table=True, sample_weight=weight)
            picked_content = content_weight.sum() + Config.EPS          # what that reduction divided by
            with torch.no_grad():
                student_ids = (F.normalize(student_sequence.detach(), p=2, dim=-1) @ table.t()).argmax(-1)
                keep = teacher_real > 0.5
                word = ((student_ids == teacher_ids) | ~keep).all(-1) & ((student_real.detach() > 0.5) == keep).all(-1)
                hits = ((student_ids == teacher_ids) & keep).sum(-1).float()
                for name, m in (("zero", ~is_noisy), ("noisy", is_noisy)):
                    w_m = reading_weight * (m & keep.any(-1)).float()
                    if float(w_m.sum()) > 0:
                        metrics["metric_aux_" + name + "_child_word_acc_cut05"] = ((word.float() * w_m).sum() / w_m.sum()).detach()
                        metrics["metric_aux_" + name + "_child_char_acc_cut05"] = (
                            (hits * w_m).sum() / (keep.sum(-1).float() * w_m).sum().clamp_min(Config.EPS)).detach()
        else:
            if lower.k > 1:
                student_sequence, teacher_sequence = lower.as_children(student_sequence), lower.as_children(teacher_sequence)
                student_real, teacher_real = student_real[:, ::lower.k], teacher_real[:, ::lower.k]
                content_weight = content_weight[:, ::lower.k]
            sequence = self._interface_vocab_ce(lower, student_sequence, teacher_sequence, content_weight, weight)
            picked_content = content_weight.sum().clamp_min(Config.EPS)  # what that reduction divided by
            with torch.no_grad():
                cos = F.cosine_similarity(student_sequence.detach(), teacher_sequence, dim=-1)
                for name, m in (("zero", ~is_noisy), ("noisy", is_noisy)):
                    w_m = content_weight.float() * (reading_weight * m.float())[:, None]
                    if float(w_m.sum()) > 0:
                        metrics["metric_aux_" + name + "_child_cos"] = ((cos.float() * w_m).sum() / w_m.sum()).detach()
        # The fixed denominator in place of the picked children's content.
        with torch.no_grad():
            content_ratio = (picked_content.float() / picked) / reference_per_slot
            # How far the level below's decode of a true child is from its own window of it, per
            # child (0 = the same content; a wrong window for a child would show here).
            child_content = content_weight.float().sum(-1)
            metrics["metric_aux_interface_content_ratio"] = content_ratio
            metrics["metric_aux_interface_content_gap"] = (
                ((child_content - reference[candidates]).abs() * reading_weight).sum()
                / (reference[candidates] * reading_weight).sum().clamp_min(Config.EPS))
        sequence = sequence * content_ratio.to(sequence.dtype)
        prob = student_real.clamp(Config.EPS, 1.0 - Config.EPS)
        toward = teacher_real.clamp(Config.EPS, 1.0 - Config.EPS)
        extent = (bce(prob, toward, reduction="none") - bce(toward, toward, reduction="none"))[:, 1:].mean(-1)
        existence = (extent * weight).mean()
        with torch.no_grad():
            for name, m in (("zero", ~is_noisy), ("noisy", is_noisy)):
                w_m = reading_weight * m.float()
                if float(w_m.sum()) > 0:
                    metrics["metric_aux_" + name + "_interface_p"] = ((p.float() * w_m).sum() / w_m.sum()).detach()
                    metrics["metric_aux_" + name + "_interface_right_pick"] = ((right_pick.float() * w_m).sum() / w_m.sum()).detach()
        return sequence, existence, torch.tensor(float(count), device=predicted.device), metrics

    @torch._dynamo.disable(recursive=False)
    def calculate_aux_decode_losses(
        self,
        clean_codes: torch.Tensor,
        input_sequence: torch.Tensor,
        all_sentence_bos_probs: torch.Tensor,
        splitter_existence_share: torch.Tensor,
        token_ids: Optional[torch.Tensor],
        original_position: Optional[torch.Tensor],
        window_ids: Optional[torch.Tensor],
        bank: Optional[dict],
        fake_negatives: Optional[torch.Tensor],
        t_dirty: torch.Tensor,
        previous_estimate: Optional[torch.Tensor],
        sc_keep: Optional[torch.Tensor],
    ) -> dict:
        """Auxiliary decoder rows (Config.AUX_DECODE_SHARE): read a small neighbourhood of a code.

        In use the decode never gets an exact code: the sampler's state is an imperfect estimate
        plus the label's noise, and a child handed down is the parent's prediction. Measured at
        205k: level 1 hands down the real word 0.97 from a unit's own code and 0.93 / 0.87 / 0.78
        from a quarter / three eighths / half of the way toward the code of the same unit with one
        letter of one child changed (3.2 degrees away), at labels 0, 0.05 and 0.10 alike, while
        isotropic noise of that size costs nothing.

        For a share of this forward's windows, drawn uniformly, the decode's base is the window's
        true code moved toward the code of the same window with one item changed (one byte at level
        0; above it one whole child, or one item inside one child: models/edit_negatives.py), by an
        angle drawn uniformly up to the first point that is as near other content as the window's
        own code (_aux_first_tie_base). Then the ordinary noise of the row's label, at every label
        alike: half of the rows mirror the clean pass (label 0, no previous estimate), half the
        dirty pass (that window's dirty label, its previous estimate and keep mask). The target is
        the window's true children and extent, with the losses those passes use: the
        reconstruction against the full reference pools and the existence loss; with
        Config.AUX_DECODE_INTERFACE also, above level 0, the interface's parent term (what the
        level below reads from the predicted children; _aux_interface_parent).

        Decoder only: the base, the targets, the shares and the labels are detached, the level
        below is frozen in the interface term, and no Compressor, Splitter or table gets a
        gradient. Every row weighs what a row of the pass it mirrors weighs (sums over the rows
        divided by the pass's full share mass or window count), so the terms scale with the share
        and not with the batch. The terms are extras (models/zonkey.py, EXTRA_LOSS_PREFIXES): every
        other term keeps its weight and loss/progress its definition. The rows draw from their own
        random stream, so every other draw of the run is unchanged.
        Returns the "aux_decode_*" loss terms and "metric_aux_*" readings ({} when off or when no
        window can be edited)."""
        share_cfg = float(self._level_setting("AUX_DECODE_SHARE", 0.0) or 0.0)
        source = getattr(self, "_edit_source", None)
        windows = clean_codes.shape[0]
        if share_cfg <= 0.0 or source is None or window_ids is None or windows < 2:
            return {}
        k = self.k
        out = {}
        with self._aux_random_stream():
            with torch.no_grad():
                eligible = ((source.weights.sum(-1) > 0) & (window_ids >= 0)).nonzero(as_tuple=True)[0]
                n_pairs = min(int(windows * share_cfg) // 2, int(eligible.numel()) // 2)
                if n_pairs < 1:
                    return {}
                # Windows uniformly among those with an owned item; the item uniformly inside
                # (local_edit_codes). The first half reads at label 0, the second at the dirty
                # label; the two kinds of edit alternate in both halves, each from a random start.
                rows = eligible[torch.randperm(eligible.numel(), device=eligible.device)[: 2 * n_pairs]]
                drawn = rows.numel()
                index = torch.arange(drawn, device=rows.device)
                noisy = index >= n_pairs
                start = torch.randint(0, 2, (2,), device=rows.device)
                fine = (index + torch.where(noisy, start[1], start[0])) % 2 == 0
                edit, ok = local_edit_codes(self, source, rows, fine)
                codes = F.normalize(clean_codes.detach().reshape(windows, -1).float(), p=2, dim=-1)
                pool = torch.cat([codes, F.normalize(self._drifting_queue.float(), p=2, dim=-1)], dim=0)
                pool_ids = torch.cat([window_ids, self._drifting_queue_ids], dim=0)
                base, move, tie, tie_edit, room, third = self._aux_first_tie_base(
                    codes[rows], edit.float(), window_ids[rows], pool, pool_ids)
                ok = ok & room
                if int(ok.sum()) < 2:
                    return {}
                rows, noisy, fine, base = rows[ok], noisy[ok], fine[ok], base[ok]
                move, tie, tie_edit, third = move[ok], tie[ok], tie_edit[ok], third[ok]
                n = rows.numel()
                t = torch.where(noisy, t_dirty.detach()[rows].to(clean_codes.dtype),
                                torch.zeros(n, device=rows.device, dtype=clean_codes.dtype))
                x = self.add_noise((base * self.upwards_norm).reshape(n, *clean_codes.shape[1:]).to(clean_codes.dtype), t)
                self_cond, keep = None, None
                if previous_estimate is not None:
                    self_cond = previous_estimate.detach()[rows]
                    keep = noisy if sc_keep is None else (sc_keep[rows] & noisy)
                seq = input_sequence.detach()[rows]
                label = self.bos_probs_to_inferred_real_position(all_sentence_bos_probs.detach()[rows])
                share = splitter_existence_share.detach()[rows]
                share_all = splitter_existence_share.detach()

            # The decode: the only part with a gradient (this level's Decompressor and Denoiser).
            denoised, is_real, layer_existence = self.compressed_to_denoised(
                x, t, self_cond=self_cond, self_cond_keep=keep, return_layer_existence=True)

            with torch.no_grad():
                # Label 0 rows weigh like a clean row. Noisy rows keep the dirty pass's protection:
                # (1 - t)^p and the identifiability of their own estimate, against the full pool.
                gate_p = float(getattr(Config, "SEQUENCE_RECON_T_GATE_POWER", 0.0))
                gate = torch.ones(n, device=x.device, dtype=denoised.dtype)
                ident = torch.ones(n, device=x.device, dtype=denoised.dtype)
                if bool(noisy.any()):
                    if gate_p != 0.0:
                        gate = torch.where(noisy, (1.0 - t.clamp(0.0, 1.0)).clamp(min=0.0) ** gate_p, gate)
                    if bool(getattr(Config, "IDENTIFIABILITY_GATE", False)):
                        estimate = self.compress(denoised.detach()[noisy], is_real.detach()[noisy])
                        ident[noisy] = self._identifiability_rows(
                            estimate, rows[noisy], clean_codes.detach(), window_ids).to(ident.dtype)
                    gate = gate * ident
                pass_weight = torch.where(
                    noisy,
                    torch.full_like(gate, float(Config.DIRTY_RECONSTRUCTION_WEIGHT[self.level])),
                    torch.full_like(gate, float(Config.CLEAN_RECONSTRUCTION_WEIGHT[self.level])))

            den_c, real_c, label_c, share_c = denoised, is_real, label, share
            if k > 1:
                den_c = self.as_children(denoised)
                real_c, label_c, share_c = is_real[:, ::k], label[:, ::k], share[:, ::k]
                share_all = share_all[:, ::k]
            mass = share_all.sum() + Config.EPS
            if self.level == 0:
                rec, _ = calculate_token_loss(
                    token_ids[rows], denoised, share, self.previous_layer,
                    noise_level=t, regression_power=Config.REGRESSION_T_POWER,
                    sample_weight=gate * pass_weight, detach_table=True)
                reconstruction = rec * (share.sum() + Config.EPS) / mass
                with torch.no_grad():
                    table = F.normalize(self.previous_layer.weight.detach(), p=2, dim=-1)
                    hit = ((F.normalize(denoised.detach(), p=2, dim=-1) @ table.t()).argmax(-1) == token_ids[rows]).to(share.dtype)
                    for name, m in (("zero", ~noisy), ("noisy", noisy)):
                        if bool(m.any()):
                            out["metric_aux_" + name + "_token_accuracy"] = (
                                (hit[m] * share[m]).sum() / share[m].sum().clamp_min(Config.EPS)).detach()
            else:
                with torch.no_grad():
                    targets = self.as_children(input_sequence.detach())
                    real_slot = targets.abs().sum(-1) > 0
                    exists_all = self.bos_probs_to_inferred_real_position(all_sentence_bos_probs.detach())[:, ::k]
                    exists_all = exists_all * real_slot.to(exists_all.dtype)
                    pos_c = original_position
                    if k > 1 and original_position is not None:
                        pos_c = original_position[:, ::k].clone()
                        pos_c[..., 1] = pos_c[..., 1] // k
                extra_sim = None
                if bank is not None and int(getattr(Config, "MINED_NEGATIVES_K", 0)) > 0:
                    extra_sim = self._extra_negative_sims(
                        den_c, share_c, {"bank": bank["codes"], "bank_ids": bank["ids"], "target_ids": bank["target_ids"][rows]})
                ce, pos_cos = self._aux_child_ce(
                    den_c, rows, targets, exists_all, slot_source_ids(pos_c), fake_negatives, extra_sim, t)
                reconstruction = (ce * share_c * (gate * pass_weight).unsqueeze(1)).sum() / mass
                with torch.no_grad():
                    for name, m in (("zero", ~noisy), ("noisy", noisy)):
                        if bool(m.any()):
                            out["metric_aux_" + name + "_positive_cosine"] = (
                                (pos_cos.detach()[m] * share_c[m]).sum() / share_c[m].sum().clamp_min(Config.EPS)).detach()
                # Optional (Config.AUX_DECODE_INTERFACE): what the level below reads from the
                # predicted children (the interface's parent term: the level below is frozen, the
                # gradient reaches this level's decode only). A predicted child can be nearest its
                # true code and still be read as other text. The rows' other terms do not change.
                if_w = float(Config.INTERFACE_CONSISTENCY_WEIGHT[self.level])
                if if_w > 0 and bank is not None and bool(getattr(Config, "AUX_DECODE_INTERFACE", False)):
                    true_children = self.as_children(seq)
                    real_rows = (true_children.abs().sum(-1) > 0).to(real_c.dtype)
                    slot_weight = real_c.detach() * real_rows * gate.unsqueeze(1)
                    with torch.no_grad():
                        # Each child's content at the level below, from that level's own window
                        # of it (the edit source knows which window a child is): the existence of
                        # its positions, summed as the interface's content weight is.
                        child = source.child_rows[rows]
                        child_real = source.lower.existence[child.clamp_min(0)].float()
                        child_content = child_real * (child_real > 0.1).float()
                        if self.previous_layer.k > 1:
                            child_content = child_content[..., ::self.previous_layer.k]
                        reference_content = child_content.sum(-1) * (child >= 0).float()
                    if_sequence, if_existence, slots, if_metrics = self._aux_interface_parent(
                        den_c, true_children, slot_weight, reference_content, bank["codes"], bank["ids"],
                        bank["target_ids"][rows], noisy)
                    # Means over the rows' slots, each slot weighted once: scaled to the rows' part
                    # of the level's children, as the ordinary interface term stands for all of them.
                    part = slots / exists_all.sum().clamp_min(Config.EPS)
                    out["aux_decode_interface_sequence_loss"] = if_sequence * part * if_w
                    out["aux_decode_interface_existence_loss"] = if_existence * part * if_w
                    out.update(if_metrics)
            out["aux_decode_reconstruction_loss"] = reconstruction

            # The extent, as _denoise_and_reconstruct scores it, over the level's window count.
            entropy = bce(label_c, label_c, reduction="none")[:, 1:].mean(1)
            exists_w = Config.EXISTS_WEIGHT[self.level]
            out["aux_decode_bos_loss"] = (
                (bce(real_c, label_c, reduction="none")[:, 1:].mean(1) - entropy).sum() / windows) * exists_w
            if layer_existence is not None and self.exists_layer_weight > 0:
                layer_c = [e[:, ::k] if k > 1 else e for e in layer_existence]
                per_layer = torch.stack([bce(e, label_c, reduction="none")[:, 1:].mean(1) for e in layer_c]).mean(0)
                out["aux_decode_layer_bos_loss"] = (
                    ((per_layer - entropy).sum() / windows) * exists_w * self.exists_layer_weight)

            with torch.no_grad():
                to_deg = 180.0 / math.pi
                out["metric_aux_rows"] = torch.tensor(float(n), device=x.device)
                out["metric_aux_row_share"] = torch.tensor(float(n) / float(windows), device=x.device)
                out["metric_aux_drawn_kept"] = torch.tensor(float(n) / float(drawn), device=x.device)
                out["metric_aux_eligible_share"] = torch.tensor(float(eligible.numel()) / float(windows), device=x.device)
                out["metric_aux_move_deg"] = (move.mean() * to_deg).detach()
                out["metric_aux_first_tie_deg"] = (tie.mean() * to_deg).detach()
                out["metric_aux_edit_deg"] = (2.0 * tie_edit.mean() * to_deg).detach()
                out["metric_aux_tie_by_other_content"] = third.float().mean().detach()
                if bool(noisy.any()):
                    out["metric_aux_noisy_identifiable"] = ident[noisy].mean().detach()
                    out["metric_aux_noisy_weight"] = gate[noisy].mean().detach()
                # Coverage by label and, above level 0, by kind of edit (rows kept after the skips).
                out["metric_aux_rows_zero"] = (~noisy).float().sum().detach()
                out["metric_aux_rows_noisy"] = noisy.float().sum().detach()
                if self.level > 0:
                    for name, m in (("fine", fine), ("whole", ~fine)):
                        out["metric_aux_rows_" + name] = m.float().sum().detach()
                        if bool(m.any()):
                            out["metric_aux_edit_deg_" + name] = (2.0 * tie_edit[m].mean() * to_deg).detach()
        return out

    @torch._dynamo.disable(recursive=False)
    def _build_edit_bank(
        self,
        all_sentence_vectors: torch.Tensor,
        is_real_inferred: torch.Tensor,
        all_p_exist_share: torch.Tensor,
        all_bos_starts: torch.Tensor,
        all_owned_end: torch.Tensor,
        all_tokens: Optional[torch.Tensor],
        child_ids: Optional[torch.Tensor],
        original_position: torch.Tensor,
        num_sentences_per_doc: torch.Tensor,
        mlm_only: bool,
    ) -> None:
        any_edit = (bool(getattr(Config, "DIRTY_EDIT_NEGATIVES", False))
                    or bool(getattr(Config, "CLEAN_EDIT_NEGATIVES", False)))
        if (self.training and not mlm_only and any_edit
                and self.level < Config.AGENT_LEVELS - 1):
            self._edit_bank = make_edit_negatives(
                self,
                all_sentence_vectors,
                is_real_inferred,
                all_p_exist_share,
                all_bos_starts,
                all_owned_end,
                all_tokens,
                child_ids,
                original_position,
                num_sentences_per_doc,
                limit=int(getattr(Config, "EDIT_NEGATIVES_LIMIT", 256)),
                count=int(getattr(Config, "EDIT_NEGATIVES_K", 2)),
                lower=getattr(self.previous_layer, "_edit_bank", None),
            )
        else:
            self._edit_bank = None
        # The auxiliary decoder rows edit this level's OWN windows (the top level's too), and a
        # fine edit goes one level down: while they are on anywhere, every level keeps its source.
        # No random draw here, and the negatives above are built exactly as without the rows.
        self._edit_source = None
        if self.training and not self.aux_rows_off and not mlm_only and _aux_decode_on():
            self._edit_source = build_edit_source(
                self,
                all_sentence_vectors,
                is_real_inferred,
                all_p_exist_share,
                all_bos_starts,
                all_owned_end,
                all_tokens,
                child_ids,
                original_position,
                num_sentences_per_doc,
                lower_source=getattr(self.previous_layer, "_edit_source", None) if self.level > 0 else None,
            )

    @torch._dynamo.disable(recursive=False)
    def _gather_edit_bank(
        self,
        original_position: Optional[torch.Tensor],
        child_ids: Optional[torch.Tensor],
        target_ids: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        any_edit = (bool(getattr(Config, "DIRTY_EDIT_NEGATIVES", False))
                    or bool(getattr(Config, "CLEAN_EDIT_NEGATIVES", False)))
        if self.level == 0 or original_position is None or not any_edit:
            return None, None
        eb = getattr(self.previous_layer, "_edit_bank", None)
        if eb is None or eb.codes.numel() == 0:
            return None, None
        with torch.no_grad():
            doc_e = original_position[:, ::self.k, 0]
            raw_p = original_position[:, ::self.k, 1]
            cpos_e = raw_p // self.k
            in_eb = ((doc_e >= 0) & (doc_e < eb.codes.shape[0])
                     & (cpos_e >= 0) & (cpos_e < eb.codes.shape[1]))
            if self.k > 1 and child_ids is not None:
                in_eb = in_eb & (raw_p >= 0) & (raw_p + self.k <= child_ids.shape[1])
            if target_ids is not None:
                in_eb = in_eb & (target_ids >= 0)
            doc_ec = doc_e.clamp(0, eb.codes.shape[0] - 1)
            cpos_ec = cpos_e.clamp(0, eb.codes.shape[1] - 1)
            edit_codes = eb.codes[doc_ec, cpos_ec].detach()
            edit_valid = eb.valid[doc_ec, cpos_ec].detach() & in_eb.unsqueeze(-1)
            return edit_codes, edit_valid

    
    @torch.no_grad()
    def _guesses_per_child(self, guess: torch.Tensor, has_guess: torch.Tensor, original_position: torch.Tensor,
                           docs: int, T: int, G: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The context guesses regrouped per document position: unit vectors [docs * T, G, D] and
        their availability [docs * T, G]. A child is a slot of every window that covers it, so
        several windows may have guessed it; the first G (in window order) are kept. Fixed
        shapes throughout (a sort, no boolean indexing); guesses without a document position
        land in a spare row that is dropped."""
        W, L, D = guess.shape
        n = W * L
        dev = guess.device
        d_idx = original_position[..., 0].reshape(n).long()
        p_idx = original_position[..., 1].reshape(n).long()
        ok = has_guess.reshape(n).bool() & (p_idx >= 0) & (p_idx < T) & (d_idx >= 0) & (d_idx < docs)
        spare = docs * T
        key = torch.where(ok, d_idx * T + p_idx, torch.full_like(p_idx, spare))
        key_s, order = torch.sort(key, stable=True)
        idx = torch.arange(n, device=dev)
        first = torch.ones(n, dtype=torch.bool, device=dev)
        first[1:] = key_s[1:] != key_s[:-1]
        rank = idx - torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), dim=0).values
        keep = (key_s < spare) & (rank < G)
        rows = torch.where(keep, key_s, torch.full_like(key_s, spare))
        cols = torch.where(keep, rank, torch.zeros_like(rank))
        codes = torch.zeros(spare + 1, G, D, device=dev, dtype=torch.float32)
        has = torch.zeros(spare + 1, G, dtype=torch.bool, device=dev)
        codes[rows, cols] = F.normalize(guess.reshape(n, D).float(), p=2, dim=-1)[order]
        has[rows, cols] = keep
        has[spare] = False
        return codes[:spare], has[:spare]

    @torch._dynamo.disable
    def calculate_ar_losses(self, doc_sequences: torch.Tensor, is_real_doc: torch.Tensor, child_ids: torch.Tensor,
                            bank: dict, extra_negatives: Optional[dict], original_position: torch.Tensor):
        """Autoregressive next-child prediction (Config.AR_WEIGHT; levels >= 1, k = 1).

        The denoiser, behind the prefix of the masked prediction ([time 0, null self-condition,
        CLS x CV]) and without the decompressor, reads each document's whole sequence of child
        codes strictly left to right (same weights, causal attention). The output at the
        position before child j is the prediction of child j: child 0 from the prefix alone,
        child j from children 0..j-1. Every real child is predicted exactly once, so every
        child carries the same weight however many windows contain it.

        Loss: cross-entropy with the reconstruction's logit 2 * atanh(cos) of the true code
        (detached) against detached negatives: AR_RANDOM_NEGATIVES codes drawn from the bank
        (this batch's real child codes and the child level's queue; one draw for all rows), the
        MINED_NEGATIVES_K bank codes nearest to the prediction, and up to AR_GUESS_NEGATIVES
        context guesses of that child. A bank code with the target's content id is never a
        negative, so the positive is not its own negative and a repeated word is not penalized.
        The gradient reaches the denoiser and, through the input, the codes read as context.

        With AR_RECONSTRUCTION_WEIGHT the level below also decodes a sample of the predictions
        (calculate_interface_consistency_loss, from_ar): see there.

        Returns (ar_loss, ar_reconstruction_sequence_loss, ar_reconstruction_existence_loss,
        metrics), all unweighted.
        """
        docs, T, D = doc_sequences.shape
        real = is_real_doc.bool() & (child_ids >= 0)
        zero = doc_sequences.new_zeros(())
        if not bool(real.any()):
            return zero, zero, zero, {}
        children = self.norm_tokens(doc_sequences)          # the scale the windows hold
        prefix = self._mlm_denoiser_prefix(docs, children.dtype)
        P = prefix.shape[1]
        x = torch.cat([prefix, children], dim=1)
        existence = torch.cat([torch.ones(docs, P, device=x.device, dtype=children.dtype),
                               is_real_doc.to(children.dtype)], dim=1)
        out = _run_compiled_stack(self.denoiser, (x, existence), x, existence, causal=True)
        pred = self.norm_tokens(out[:, P - 1:P - 1 + T])    # slot j: child j, from the prefix and children < j

        N = docs * T
        pred_n = F.normalize(pred.reshape(N, D).float(), p=2, dim=-1)
        valid = real.reshape(N)
        with torch.no_grad():
            tgt_n = F.normalize(doc_sequences.detach().reshape(N, D).float(), p=2, dim=-1)
            tgt_ids = torch.where(real, child_ids, torch.full_like(child_ids, -1))
            bank_codes, bank_ids = bank["codes"], bank["ids"]
        pos = (pred_n * tgt_n).sum(-1, keepdim=True)
        # Column 0 is the positive and is always "available": a row without a real child then
        # scores 0 with a zero gradient (a row of -inf would turn into NaN in the backward).
        cols, avail = [pos], [torch.ones(N, 1, dtype=torch.bool, device=pos.device)]
        n_random = 0
        R = int(getattr(Config, "AR_RANDOM_NEGATIVES", 64))
        if R > 0 and bank_codes.shape[0] > 0:
            with torch.no_grad():
                draw = torch.randint(0, bank_codes.shape[0], (R,), device=pos.device)
                draw_ids = bank_ids[draw]
                draw_ok = (draw_ids[None, :] >= 0) & (draw_ids[None, :] != tgt_ids.reshape(N, 1)) & valid[:, None]
            cols.append(pred_n @ bank_codes[draw].t())
            avail.append(draw_ok)
            n_random = R
        if int(getattr(Config, "MINED_NEGATIVES_K", 0)) > 0 and bank_codes.shape[0] > 0:
            mined = self._extra_negative_sims(pred, valid.reshape(docs, T).to(pred.dtype),
                                              {"bank": bank_codes, "bank_ids": bank_ids, "target_ids": tgt_ids})
            if mined is not None:
                mined = mined.reshape(N, -1).float()
                cols.append(mined)
                avail.append(mined > -1.0)                    # -1 marks "none" there
        guess_at = None
        G = int(getattr(Config, "AR_GUESS_NEGATIVES", 3))
        guess_w = float(getattr(Config, "AR_GUESS_WEIGHT", 1.0))
        if G > 0 and guess_w > 0 and extra_negatives is not None and extra_negatives.get("guess") is not None:
            g_codes, g_has = self._guesses_per_child(extra_negatives["guess"], extra_negatives["has_guess"],
                                                     original_position, docs, T, G)
            guess_at = sum(c.shape[1] for c in cols)
            cols.append((pred_n[:, None, :] * g_codes).sum(-1))
            avail.append(g_has & valid[:, None])
        cos = torch.cat(cols, dim=1)
        ok = torch.cat(avail, dim=1)
        raw = 2 * torch.atanh(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        logits = raw
        if guess_at is not None and guess_w != 1.0:
            shift = torch.zeros(cos.shape[1], device=cos.device, dtype=raw.dtype)
            shift[guess_at:guess_at + G] = math.log(guess_w)
            logits = raw + shift
        logits = logits.masked_fill(~ok, float("-inf"))
        ce = torch.logsumexp(logits, dim=-1) - logits[:, 0]
        n_valid = valid.sum().clamp_min(1)
        ar_loss = (ce * valid.to(ce.dtype)).sum() / n_valid

        metrics = {}
        with torch.no_grad():
            vf = valid.to(ce.dtype)
            probs = torch.softmax(logits, dim=-1)
            metrics["metric_ar_p"] = (probs[:, 0] * vf).sum() / n_valid
            metrics["metric_ar_top1"] = ((logits.argmax(-1) == 0).to(ce.dtype) * vf).sum() / n_valid
            angle = torch.rad2deg(torch.acos(pos[:, 0].clamp(-1.0, 1.0)))
            metrics["metric_ar_angle"] = (angle * vf).sum() / n_valid
            if n_random > 0:
                # The fixed task: the true code against the random real codes only.
                fixed = raw[:, :1 + n_random].masked_fill(~ok[:, :1 + n_random], float("-inf"))
                metrics["metric_ar_fixed_ce"] = ((torch.logsumexp(fixed, -1) - fixed[:, 0]) * vf).sum() / n_valid
            if guess_at is not None:
                g_ok = ok[:, guess_at:guess_at + G]
                has_any = g_ok.any(-1)
                n_g = has_any.sum().clamp_min(1)
                pair = torch.cat([raw[:, :1], raw[:, guess_at:guess_at + G].masked_fill(~g_ok, float("-inf"))], dim=1)
                # True code against its guesses only: log 2 with one guess when the prediction
                # cannot tell them apart.
                metrics["metric_ar_guess_ce"] = ((torch.logsumexp(pair, -1) - pair[:, 0]) * has_any.to(ce.dtype)).sum() / n_g
                metrics["metric_ar_beats_guess"] = ((pair.argmax(-1) == 0) & has_any).to(ce.dtype).sum() / n_g
                metrics["metric_ar_guess_share"] = has_any.to(ce.dtype).sum() / n_valid
            # Copying: the prediction is closer to the child just read than to the true one.
            prev_n = torch.roll(tgt_n.reshape(docs, T, D), shifts=1, dims=1)
            has_prev = real.clone()
            has_prev[:, 0] = False
            has_prev[:, 1:] &= real[:, :-1]
            prev_cos = (pred_n.reshape(docs, T, D) * prev_n).sum(-1)
            hp = has_prev.to(ce.dtype)
            metrics["metric_ar_copy"] = ((prev_cos > pos.reshape(docs, T)).to(ce.dtype) * hp).sum() / hp.sum().clamp_min(1)

        rec_sequence, rec_existence = zero, zero
        lower = self.previous_layer
        if (float(self._level_setting("AR_RECONSTRUCTION_WEIGHT", 0.0) or 0.0) > 0
                and getattr(lower, "ar_time_token", None) is not None):
            rec_sequence, rec_existence, rec_metrics = self.calculate_interface_consistency_loss(
                pred, children, valid.reshape(docs, T).to(pred.dtype),
                bank={"codes": bank_codes, "ids": bank_ids, "target_ids": tgt_ids}, displaced=None, from_ar=True)
            renamed = {"metric_interface_p": "metric_ar_bank_p", "metric_interface_right_pick": "metric_ar_right_pick",
                       "metric_child_char_acc": "metric_ar_child_char_acc", "metric_child_word_acc": "metric_ar_child_word_acc",
                       "metric_child_word_admitted": "metric_ar_child_word_admitted",
                       "metric_child_tail_char_acc_1": "metric_ar_tail_char_acc_1",
                       "metric_child_tail_char_acc_3": "metric_ar_tail_char_acc_3",
                       "metric_child_cos": "metric_ar_child_cos",
                       # AR_DECODE_PASSES > 1: the same measures after the last pass
                       "metric_child_char_acc_final": "metric_ar_child_char_acc_final",
                       "metric_child_word_acc_final": "metric_ar_child_word_acc_final",
                       "metric_child_cos_final": "metric_ar_child_cos_final",
                       "progress_interface_sequence_loss": "metric_ar_reconstruction_unweighted"}
            for old, new in renamed.items():
                if old in rec_metrics:
                    metrics[new] = rec_metrics[old]
            # AR_SNAP_TARGET: did the last pass land on the unit the predicted code pointed at.
            for key, value in rec_metrics.items():
                if key.startswith("metric_ar_snap_"):
                    metrics[key] = value
        # The ramp (Config.AR_SCALE, set by the trainer) is applied here, outside the compiled
        # graph: a value that changes every step must not become a guard of a compiled frame.
        scale = float(getattr(Config, "AR_SCALE", 1.0))
        metrics["metric_ar_loss_unweighted"] = ar_loss.detach()
        metrics["metric_ar_scale"] = ar_loss.detach().new_tensor(scale)
        return ar_loss * scale, rec_sequence * scale, rec_existence * scale, metrics

    def calculate_mlm_loss(
        self,
        input_sequence,
        is_real_inferred,
        splitter_existence_share,
        doc_sequences,
        is_real_doc_position_boolean,
        original_position,
        replacement_prob=0.25,
        num_negatives=63,
        fake_negatives=None,
        previous_denoised=None,
        full_reconstruction_ratio=0.85,
        use_compressor=False,
        doc_content_ids=None
        ):
        # doc_content_ids [docs, T]: what each document position holds (the characters at level 0);
        # a negative holding the target's content is redrawn (see draw_mlm_negatives).
        if self.level == 1: #move to config, keep compatible with reconstruction
            full_reconstruction_ratio = 0.85
        batch_size, seq_len, hidden_dim = input_sequence.shape
        doc_batch, doc_seq_len, _ = doc_sequences.shape
        device = input_sequence.device
        # MLM_SHARE_MEAN: the loss is the share-weighted MEAN over the masked positions, like the
        # reconstruction losses (sum of ce * share over the sum of the shares). False: the
        # share-weighted sum over the NUMBER of masked positions, which counts every slot of a
        # window, the text behind its unit included (shares ~0.01 there): the value is the mean
        # times about 1 / (boundary rate * window length), about 1/4, and moves with the rate.
        share_mean = bool(getattr(Config, "MLM_SHARE_MEAN", False))

        def mlm_denominator(mask):
            if share_mean:
                return (splitter_existence_share * mask.float()).sum()
            return mask.float().sum()
        
        # Masking is per child: with k tokens per child all k are masked together, and the
        # prediction is scored as a whole child (k = 1: per position, as before).
        k = self.k
        n_units = seq_len // k
        unit_share = splitter_existence_share[:, ::k]
        replace_mask = torch.rand(batch_size, n_units, device=device) < replacement_prob
        replace_mask = replace_mask & (unit_share > 0)

        replace_probs = torch.rand(batch_size, n_units, device=device)

        use_mask = (replace_mask & (replace_probs < 0.8)).repeat_interleave(k, dim=1)
        use_random = (replace_mask & (replace_probs >= 0.8) & (replace_probs < 0.9)).repeat_interleave(k, dim=1)

        corrupted_input = input_sequence

        mask_vector_expanded = self.mask_vector.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, hidden_dim)
        corrupted_input = torch.where(
            use_mask.unsqueeze(-1),
            mask_vector_expanded,
            corrupted_input
        )

        random_vectors = torch.randn(batch_size, seq_len, hidden_dim, device=device)
        random_vectors = self.norm_tokens(random_vectors)
        corrupted_input = torch.where(
            use_random.unsqueeze(-1),
            random_vectors,
            corrupted_input
        )
        x = corrupted_input
        if use_compressor:
            # The compressor's own layout: [CLS x CV; sequence], as in compress().
            prefix_len = Config.COMPRESSION_VECTORS[self.level]
            x = torch.cat([self.compressor_cls_emd.expand(x.shape[0], -1, -1), x], dim=1)
            is_real_inferred = torch.cat([self.compressor_cls_existence_probs.expand(x.shape[0], -1), is_real_inferred], dim=1)
            x = _run_compiled_stack(self.compressor, (x, is_real_inferred), x, is_real_inferred)
        else:
            # The denoiser's decode layout (see _mlm_denoiser_prefix).
            prefix = self._mlm_denoiser_prefix(x.shape[0], x.dtype)
            prefix_len = prefix.shape[1]
            x = torch.cat([prefix, x], dim=1)
            is_real_inferred = torch.cat([
                torch.ones(x.shape[0], prefix_len, device=is_real_inferred.device, dtype=is_real_inferred.dtype),
                is_real_inferred], dim=1)
            x = _run_compiled_stack(self.denoiser, (x, is_real_inferred), x, is_real_inferred)
        x = x[:, prefix_len:]
        encoder_output = self.norm_tokens(x)
        if k > 1:   # whole children from here on
            assert previous_denoised is None
            encoder_output = self.as_children(encoder_output)
            doc_sequences = self.as_children(doc_sequences)
            is_real_doc_position_boolean = is_real_doc_position_boolean[:, ::k]
            original_position = original_position[:, ::k].clone()
            original_position[..., 1] = original_position[..., 1] // k
            splitter_existence_share = unit_share
            seq_len, hidden_dim = n_units, k * hidden_dim
            doc_batch, doc_seq_len, _ = doc_sequences.shape
            fake_negatives = None

        doc_mask = is_real_doc_position_boolean.reshape(-1)
        doc_sequences_flat = doc_sequences.reshape(-1, hidden_dim)
        
        num_total_positions = doc_batch * doc_seq_len
        num_valid = doc_mask.sum().item()
        
        if num_valid <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        encoder_output_flat = encoder_output.reshape(-1, hidden_dim)
        original_position_flat = original_position.reshape(-1, 2)
        content_flat = None
        if doc_content_ids is not None and k == 1:
            content_flat = doc_content_ids.reshape(-1).to(device)

        fake_neg_norm = None
        if fake_negatives is not None and fake_negatives.shape[0] > 0:
            fake_neg_norm = F.normalize(fake_negatives, p=2, dim=-1)
        if previous_denoised is None:
            # Only the masked positions carry loss, so only they are scored (same value as before).
            # The all-queries x all-document-positions similarity matrix was O(batch^2): ~8 GB in one
            # allocation at batch 24, which failed under WSL ("CUDA driver error: device not ready").
            # gathered_dot computes only the scored entries (positive first, then the negatives).
            sel = replace_mask.reshape(-1).nonzero().squeeze(1)
            denom = replace_mask.float().sum() + Config.EPS
            if share_mean:
                denom = splitter_existence_share.reshape(-1)[sel].sum() + Config.EPS
            if sel.numel() == 0:
                return encoder_output_flat.sum() * 0.0
            q_norm = F.normalize(encoder_output_flat[sel], p=2, dim=-1)
            targets_norm = F.normalize(doc_sequences_flat, p=2, dim=-1)
            pos_ix = original_position_flat[sel, 0] * doc_seq_len + original_position_flat[sel, 1]
            sample_probs = doc_mask.float()
            sample_probs = sample_probs / (sample_probs.sum() + Config.EPS)
            sampled, left = draw_mlm_negatives(sample_probs, pos_ix, num_negatives, content_flat)
            sims = gathered_dot(q_norm, targets_norm, torch.cat([pos_ix.unsqueeze(1), sampled], dim=1))
            if fake_neg_norm is not None:
                sims = torch.cat([sims, q_norm @ fake_neg_norm.T], dim=1)
            logits = 2 * torch.atanh(torch.clamp(sims, min=Config.EPS - 1, max=1 - Config.EPS))
            if bool(left.any()):     # no other candidate was found: such a negative scores nothing
                logits = torch.cat([logits[:, :1], logits[:, 1:1 + num_negatives].masked_fill(left, -1e4),
                                    logits[:, 1 + num_negatives:]], dim=1)
            ce = F.cross_entropy(logits, torch.zeros(sel.numel(), dtype=torch.long, device=device), reduction='none')
            return (ce * splitter_existence_share.reshape(-1)[sel]).sum() / denom

        N_queries = encoder_output_flat.shape[0]
        
        encoder_output_norm = F.normalize(encoder_output_flat, p=2, dim=-1)
        targets_norm = F.normalize(doc_sequences_flat, p=2, dim=-1)
        
        doc_idx = original_position_flat[:, 0]
        pos_idx = original_position_flat[:, 1]
        positive_indices = doc_idx * doc_seq_len + pos_idx
        
        sample_probs = doc_mask.float()
        sample_probs = sample_probs / (sample_probs.sum() + Config.EPS)
        
        # Draw all negatives as a flat batch (avoids expanding sample_probs to N_queries x doc_total);
        # a negative at the positive's own position (or with its content) is redrawn.
        sampled_indices, left = draw_mlm_negatives(sample_probs, positive_indices, num_negatives, content_flat)

        # Compute full similarity matrix: (N_queries, doc_total) — much smaller than
        # gathering (N_queries, num_neg, hidden) and doing elementwise multiply+sum.
        full_sim = torch.matmul(encoder_output_norm, targets_norm.T)
        pos_sim = full_sim[torch.arange(N_queries, device=device), positive_indices]
        neg_sim = torch.gather(full_sim, 1, sampled_indices)
        del full_sim
        if bool(left.any()):
            neg_sim = neg_sim.masked_fill(left, -1.0)

        # Pre-normalize fake negatives if present (used in both dirty and clean paths)
        fake_neg_norm = None
        if fake_negatives is not None and fake_negatives.shape[0] > 0:
            fake_neg_norm = F.normalize(fake_negatives, p=2, dim=-1)

        if previous_denoised is not None:
            # === Segment-based dirty MLM loss (analogous to dirty reconstruction) ===
            # previous_denoised is sentence-level (batch_size, seq_len, hidden_dim),
            # same shape as input_sequence / encoder_output.
            # Use arc_cosine_similarity_seq for the positive similarity (segment-aware),
            # direct cosine for negatives (they come from doc-level, no matching previous).

            # Segment positive similarity via optimal interpolation
            pos_sim_arc, _, optimal_t = arc_cosine_similarity_seq(
                previous_denoised,
                encoder_output,
                input_sequence,
                splitter_existence_share
            )
            pos_sim_arc = pos_sim_arc.reshape(-1)  # (N_queries,)

            # Segment contrastive loss (segment pos + direct neg)
            all_sim_seg = torch.cat([pos_sim_arc.unsqueeze(1), neg_sim], dim=1)
            if fake_neg_norm is not None:
                fake_sim = torch.matmul(encoder_output_norm, fake_neg_norm.T)
                all_sim_seg = torch.cat([all_sim_seg, fake_sim], dim=1)
            logits_seg = 2 * torch.atanh(torch.clamp(all_sim_seg, min=Config.EPS-1, max=1-Config.EPS))
            labels = torch.zeros(N_queries, dtype=torch.long, device=device)
            ce_seg = F.cross_entropy(logits_seg, labels, reduction='none')

            # Direct contrastive loss (direct pos + direct neg)
            all_sim_direct = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            if fake_neg_norm is not None:
                all_sim_direct = torch.cat([all_sim_direct, fake_sim], dim=1)
            logits_direct = 2 * torch.atanh(torch.clamp(all_sim_direct, min=Config.EPS-1, max=1-Config.EPS))
            ce_direct = F.cross_entropy(logits_direct, labels, reduction='none')

            # Blend segment and direct losses
            ce_loss = (1.0 - full_reconstruction_ratio) * ce_seg + full_reconstruction_ratio * ce_direct
            ce_loss = ce_loss.reshape(batch_size, seq_len)
            ce_loss = ce_loss * splitter_existence_share
            weighted_loss = ce_loss * replace_mask.float()
            total_loss = weighted_loss.sum() / (mlm_denominator(replace_mask) + Config.EPS)
            return total_loss

        # === Clean MLM path (no previous_denoised) ===
        all_sim = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)

        if fake_neg_norm is not None:
            fake_sim = torch.matmul(encoder_output_norm, fake_neg_norm.T)  # (N_queries, K)
            all_sim = torch.cat([all_sim, fake_sim], dim=1)

        logits = 2 * torch.atanh(torch.clamp(all_sim, min=Config.EPS-1, max=1-Config.EPS))
        
        labels = torch.zeros(N_queries, dtype=torch.long, device=device)
        
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        ce_loss = ce_loss.reshape(batch_size, seq_len)
        ce_loss = ce_loss * splitter_existence_share
        
        weighted_loss = ce_loss * replace_mask.float()
        
        total_loss = weighted_loss.sum() / (mlm_denominator(replace_mask) + Config.EPS)
        
        return total_loss
    
    def training_forward(self, input_sequence: torch.Tensor, is_real_inferred: torch.Tensor,all_sentence_bos_probs: torch.Tensor, splitter_existence_share: torch.Tensor,
                         token_ids: Optional[torch.Tensor] = None,
                         num_sentences_per_doc: Optional[torch.Tensor] = None,
                         original_position: Optional[torch.Tensor] = None,
                         is_real_doc_position_boolean: Optional[torch.Tensor] = None,
                         doc_sequences: Optional[torch.Tensor] = None,
                         mlm_only: Optional[bool] = False,
                         fake_negatives: Optional[torch.Tensor] = None,
                         window_ids: Optional[torch.Tensor] = None,
                         child_ids: Optional[torch.Tensor] = None,
                         upward_is_real: Optional[torch.Tensor] = None,
                         doc_token_ids: Optional[torch.Tensor] = None,
                         child_time_token: Optional[torch.Tensor] = None,
                         ) -> torch.Tensor:
        # window_ids [windows]: content id of each window (this level's codes).
        # child_ids [docs, T]: content id of each input position (None at level 0).
        # doc_token_ids [docs, T]: the characters at level 0 (None above): two positions with the
        # same character hold the very same input vector, so the MLM never takes one as a negative
        # of the other.
        # upward_is_real [windows, L]: existence for the codes passed up (forward,
        # Config.ONE_LEVEL_GRADIENTS); None: the codes passed up are clean_compressed itself.
        input_sequence = self.norm_tokens(input_sequence)

        use_mlm = bool(getattr(Config, "MLM_LOSSES", True))
        mlm_loss = None
        if use_mlm:
            mlm_loss = self.calculate_mlm_loss(
                    input_sequence,
                    is_real_inferred,
                    splitter_existence_share,
                    doc_sequences,
                    is_real_doc_position_boolean,
                    original_position,
                    replacement_prob=0.2,
                    num_negatives=100,
                    fake_negatives=fake_negatives,
                    doc_content_ids=doc_token_ids
                )
            mlm_loss_c = self.calculate_mlm_loss(
                    input_sequence,
                    is_real_inferred,
                    splitter_existence_share,
                    doc_sequences,
                    is_real_doc_position_boolean,
                    original_position,
                    replacement_prob=0.2,
                    num_negatives=100,
                    fake_negatives=fake_negatives,
                    use_compressor=True,
                    doc_content_ids=doc_token_ids
                )
            mlm_loss = (mlm_loss + mlm_loss_c) / 2

        
        # if token_ids is None:
        #     mlm_loss = self.calculate_mlm_loss(
        #         input_sequence,
        #         is_real_inferred,
        #         splitter_existence_share,
        #         doc_sequences,
        #         is_real_doc_position_boolean,
        #         original_position,
        #         replacement_prob=0.2,
        #         num_negatives=100,
        #         fake_negatives=fake_negatives,
        #     )
        # else:
        #     mlm_loss = torch.zeros(1, device=input_sequence.device).mean()
        
        # if mlm_only:
        #     return None, None, {"clean_mlm_loss": mlm_loss}, None, None
        
        # original_is_real = is_real_inferred
        clean_compressed = self.compress(input_sequence, is_real_inferred)
        # The same codes for the level above, with no path into the level below.
        upward_compressed = (clean_compressed if upward_is_real is None
                             else self.compress(input_sequence.detach(), upward_is_real))
        doc_ids = original_position[:,0,0]
        batch = clean_compressed.shape[0]

        # Child-code bank (levels >= 1, no grad), built once and shared by the mined negatives
        # (C5b) and the interface weighting (C4b): this batch's child codes at real positions
        # plus the child level's queue, their content ids, and the content id of every slot's
        # true child (-1 where there is none).
        bank = None
        extra_negatives = None
        edit_codes, edit_valid = None, None
        target_ids = None
        if self.level > 0 and child_ids is not None:
            with torch.no_grad():
                if self._child_level is not None:
                    # k > 1: the bank holds whole child codes (the interface compares children)
                    c_codes, c_real, c_ids = self._child_level
                    real_grid = c_real.bool()
                    bank_codes = F.normalize(c_codes[real_grid].detach().float(), p=2, dim=-1)
                    bank_ids = c_ids[real_grid]
                else:
                    real_grid = is_real_doc_position_boolean.bool()
                    bank_codes = F.normalize(doc_sequences[real_grid].detach().float(), p=2, dim=-1)
                    bank_ids = child_ids[real_grid]
                lower = self.previous_layer
                # Whole queue buffer; unfilled slots carry id -1 and are masked where used. A
                # slice by the fill count made torch.compile recompile this frame every step
                # until the queue was full, then give up and run it eagerly.
                bank_codes = torch.cat([bank_codes, lower._drifting_queue.float()], dim=0)
                bank_ids = torch.cat([bank_ids, lower._drifting_queue_ids], dim=0)
                T_doc = child_ids.shape[1]
                pos = original_position[..., 1]
                in_range = (pos >= 0) & (pos < T_doc)
                target_ids = child_ids[original_position[..., 0], pos.clamp(0, T_doc - 1)]
                target_ids = torch.where(in_range, target_ids, torch.full_like(target_ids, -1))
                if self.k > 1:   # token id -> its child's id, one per child slot
                    target_ids = torch.where(target_ids >= 0, target_ids // self.k, target_ids)[:, ::self.k]

                flat_real = real_grid.reshape(-1)
                bank_row_grid = torch.where(
                    flat_real,
                    flat_real.long().cumsum(0) - 1,
                    torch.full_like(flat_real, -1, dtype=torch.long),
                ).view_as(real_grid)
                doc_slot = original_position[:, ::self.k, 0]
                raw_slot_p = original_position[:, ::self.k, 1]
                cpos_slot = raw_slot_p // self.k
                in_grid = ((doc_slot >= 0) & (doc_slot < real_grid.shape[0])
                           & (cpos_slot >= 0) & (cpos_slot < real_grid.shape[1]))
                if self.k > 1:
                    in_grid = in_grid & (raw_slot_p >= 0) & (raw_slot_p + self.k <= T_doc)
                doc_sc = doc_slot.clamp(0, max(real_grid.shape[0] - 1, 0))
                cpos_sc = cpos_slot.clamp(0, max(real_grid.shape[1] - 1, 0))
                target_bank_row = torch.where(in_grid, bank_row_grid[doc_sc, cpos_sc], torch.full_like(doc_slot, -1))
                bank = {"codes": bank_codes, "ids": bank_ids, "target_ids": target_ids}
                ps = getattr(lower, "_last_packed_share", None)
                po = getattr(lower, "_last_packed_owned_len", None)
                if ps is not None and po is not None and ps.shape[:2] == real_grid.shape:
                    in_ps = in_grid & (target_bank_row >= 0)
                    bank["target_bank_row"] = target_bank_row
                    bank["lower_share"] = ps[doc_sc, cpos_sc] * in_ps.unsqueeze(-1).to(ps.dtype)
                    bank["lower_owned_len"] = torch.where(in_ps, po[doc_sc, cpos_sc], torch.zeros_like(doc_slot))
            edit_codes, edit_valid = self._gather_edit_bank(original_position, child_ids, target_ids)
            # Context guesses (C5a): computed outside the checkpointed pass, from the
            # splitter-derived existence, never fed to the identifiability gate. At k > 1 the
            # guesses, the bank and the target ids are whole children, like the loss they join.
            extra_negatives = {"bank": bank_codes, "bank_ids": bank_ids, "target_ids": target_ids}
            if int(getattr(Config, "MLM_ALT_PASSES", 2)) > 0:
                guess, has_guess = self._mlm_alternatives(input_sequence, is_real_inferred, splitter_existence_share)
                extra_negatives.update(guess=guess, has_guess=has_guess)
            ar_extra = extra_negatives          # the guesses, whether or not the reconstruction uses them
            if int(getattr(Config, "MINED_NEGATIVES_K", 0)) <= 0 and "guess" not in extra_negatives:
                extra_negatives = None

        # Autoregressive next-child prediction over each document's whole child sequence
        # (Config.AR_WEIGHT). After the bank and the context guesses above, which it reuses.
        ar_out = None
        if self.ar_weight > 0 and bank is not None:
            assert self.k == 1, "AR_WEIGHT needs one token per child at this level"
            ar_out = self.calculate_ar_losses(doc_sequences, is_real_doc_position_boolean, child_ids,
                                              bank, ar_extra, original_position)

        # === Pass 1: structural anchor at t=0 (clean) ===
        # Trains the decode-at-t=0 regime (the ODE's final step, and how a parent's
        # predicted children are decoded) plus the near-data-only structural losses
        # (stitcher). The decoder input is the code moved by a small random angle
        # (t_aug, Config.CLEAN_NOISE_T_RANGE) while the label stays t=0, so decoding at
        # t=0 must work in a neighbourhood of every real code, not only exactly at it
        # (at 885k a 0.23 degree off-manifold nudge cut L0 char accuracy to ~50%).
        # Gradient still reaches the codes: this pass may shape them, and it pushes them
        # apart until they survive the noise.
        t_clean = torch.zeros(batch, device=clean_compressed.device, dtype=clean_compressed.dtype)
        t_aug = self._sample_clean_noise_t(batch, clean_compressed.device, clean_compressed.dtype)
        clean_input = self.add_noise(clean_compressed, t_aug)
        clean_input, margin_moved = self._neighbor_margin(clean_compressed, clean_input, t_aug, window_ids)
        clean_edit_on = bool(getattr(Config, "CLEAN_EDIT_NEGATIVES", False))
        clean_extras = extra_negatives
        if clean_edit_on and edit_codes is not None and edit_valid is not None:
            clean_extras = dict(extra_negatives) if extra_negatives is not None else {}
            clean_extras["edit_codes"] = edit_codes
            clean_extras["edit_valid"] = edit_valid
        denoised_clean, clean_losses, is_real_inferred = self.denoise_and_reconstruct(
            clean_input, input_sequence, all_sentence_bos_probs, t_clean, splitter_existence_share,
            token_ids=token_ids,
            num_sentences_per_doc=num_sentences_per_doc,
            original_position=original_position,
            clean=True,
            fake_negatives=fake_negatives,
            skip_add_noise=True,
            extra_negatives=clean_extras,
        )

        # Generative passes (FM, dirty) treat codes as data (Config.DETACH_GENERATIVE_TARGETS):
        # their input and targets carry no gradient back into the codes, so the flow loss
        # cannot pull every code toward the denoiser's average prediction. gate_codes feeds
        # the identifiability gate (Config.IDENTIFIABILITY_GATE).
        detach = bool(getattr(Config, "DETACH_GENERATIVE_TARGETS", False))
        fm_source = clean_compressed.detach() if detach else clean_compressed
        gate_codes = clean_compressed.detach()

        # === Pass 2: flow-matching denoiser across the whole path ===
        # The schedule position u = U(0,1)^T_FM_EXPONENT (exponent < 1 shifts mass toward the
        # high-noise regime generation starts from) is mapped to this level's t through the
        # effective-SNR schedule (u_to_t), the same map the sampler uses.
        fm_losses = None
        use_fm = bool(getattr(Config, "FM_PASS", True))
        t_fm_exp = float(self._level_setting("T_FM_EXPONENT", 1.0))
        u_fm = torch.rand(batch, device=clean_compressed.device, dtype=clean_compressed.dtype) ** t_fm_exp
        t_fm = self.u_to_t(u_fm)
        x_t_fm = self.add_noise(fm_source, t_fm) if use_fm else None

        # Train self-conditioning on the exact state distribution used by sampling:
        # estimate x0, take one sampler-sized tangent step, then train the next state
        # with the previous estimate as conditioning. Keep null conditioning on half
        # of batches so the first sampler step remains trained.
        fm_self_cond = None
        fm_train_x = x_t_fm
        fm_train_t = t_fm
        if use_fm and Config.USE_SELF_COND and torch.rand((), device=clean_compressed.device) < 0.5:
            with torch.no_grad():
                preliminary, preliminary_real = self.compressed_to_denoised(
                    x_t_fm, t_fm, self_cond=None)
                fm_self_cond = self.compress(preliminary, preliminary_real)
                x_t_unit = F.normalize(x_t_fm.reshape(batch, -1), p=2, dim=-1)
                estimate_unit = F.normalize(fm_self_cond.reshape(batch, -1), p=2, dim=-1)
                preliminary_velocity = (
                    self._sphere_log_map(x_t_unit, estimate_unit)
                    / t_fm.reshape(batch, 1).clamp_min(1e-3)
                )
                # One sampler step: 1/DIFFUSION_STEPS in u, exactly as generate() steps.
                fm_train_t = self.u_to_t((u_fm - 1.0 / Config.DIFFUSION_STEPS).clamp_min(0.0))
                delta_t = t_fm - fm_train_t
                fm_train_x = (
                    self._sphere_exp_map(
                        x_t_unit, preliminary_velocity * delta_t.reshape(batch, 1)
                    ) * self.upwards_norm
                ).reshape_as(x_t_fm)
        if use_fm:
            denoised_fm, fm_losses, is_real_inferred_fm = self.denoise_and_reconstruct(
                fm_train_x, input_sequence, all_sentence_bos_probs, fm_train_t, splitter_existence_share,
                token_ids=token_ids,
                num_sentences_per_doc=num_sentences_per_doc,
                original_position=original_position,
                clean=False,
                fake_negatives=fake_negatives,
                self_cond=fm_self_cond,
                skip_add_noise=True,
                x0_target=fm_source,
                compute_flow_loss=True,
                detach_targets=detach,
                gate_codes=gate_codes,
                gate_ids=window_ids,
            )

        # === Pass 3: DDMM "dirty" denoiser on a self-generated intermediate ===
        # Build a realistic off-path state the sampler actually visits (denoise a noised
        # vector, then re-compress, same as the generation loop), then train the denoiser
        # to refine it, with the intermediate also fed back as self-conditioning (this is
        # the sampler's situation: previous estimate available, noisy input).
        # t_dirty follows the FM pass's noise distribution, and the intermediate estimate is
        # always made at an equal or higher noise level, t_mid = u_to_t(u + (1 - u) * b) with
        # b ~ Beta(1, 3): the self-condition is never sharper than the sampler's previous,
        # noisier step. Small b teaches small refinements, large b big jumps to the answer;
        # the identifiability gate drops hopeless high-noise targets, and (1 - t_mid) keeps
        # down-weighting uninformative intermediates.
        with torch.no_grad():
            u_dirty = torch.rand(batch, device=clean_compressed.device, dtype=clean_compressed.dtype) ** t_fm_exp
            b_mid = self.beta_dist.sample((batch,)).to(clean_compressed.dtype)
            t_dirty = self.u_to_t(u_dirty)
            t_mid = self.u_to_t(u_dirty + (1.0 - u_dirty) * b_mid)
        denoised_mid, recompressed = self._dirty_estimate(clean_compressed, t_mid)
        with torch.no_grad():
            # DIRTY_TRUE_CODE_PROB: these samples are centered on the true code with the null
            # self-condition (the FM pass's input), weighted as a clean estimate (1 - t_mid -> 1).
            q_true = float(getattr(Config, "DIRTY_TRUE_CODE_PROB", 0.0))
            sc_keep = None
            fresh = None
            mid_weight = 1.0 - t_mid
            if q_true > 0:
                fresh = torch.rand(batch, device=clean_compressed.device) < q_true
                # DIRTY_SELF_COND_PROB: the self-condition is drawn independently of the centre.
                # None keeps the old coupling (self-condition exactly on the estimate-centred
                # states). With the coupling the token tells the model which kind of state it
                # holds: a self-conditioned state never carried evidence beyond the estimate, so
                # the model learned to ignore the state, and with it the sampler's fresh noise,
                # whenever it was self-conditioned (475k: two re-noisings of one estimate gave
                # estimates 0.5 degrees apart with the token, 5.5 without, at level 0).
                p_sc = getattr(Config, "DIRTY_SELF_COND_PROB", None)
                if p_sc is None:
                    sc_keep = ~fresh
                else:
                    sc_keep = torch.rand(batch, device=clean_compressed.device) < float(p_sc)
                mid_weight = torch.where(fresh, torch.ones_like(mid_weight), mid_weight)
        # Select outside no_grad so estimate-centered rows keep their gradient.
        center = recompressed
        if fresh is not None:
            center = torch.where(fresh.view(-1, *([1] * (recompressed.dim() - 1))), fm_source.detach(), recompressed)
        dirty_self_cond = recompressed if Config.USE_SELF_COND else None
        dirty_share = splitter_existence_share * mid_weight.unsqueeze(1)
        dirty_flow = bool(getattr(Config, "DIRTY_FLOW_LOSS", False))
        dirty_flow_gate = dirty_flow and bool(getattr(Config, "DIRTY_FLOW_GATE", False))
        dirty_edit_on = bool(getattr(Config, "DIRTY_EDIT_NEGATIVES", False))
        dirty_extras = (dict(extra_negatives)
                        if (extra_negatives is not None and bool(getattr(Config, "DIRTY_EXTRA_NEGATIVES", False)))
                        else None)
        if dirty_edit_on and edit_codes is not None and edit_valid is not None:
            if dirty_extras is None:
                dirty_extras = {}
            dirty_extras["edit_codes"] = edit_codes
            dirty_extras["edit_valid"] = edit_valid
        dirty_if_w = float(self._level_setting("DIRTY_INTERFACE_WEIGHT", 0.0) or 0.0)
        # DDMM_PATH_WEIGHT: this share of the DDMM pass's reconstruction loss scores the answer
        # against the path from the estimate the state was built from (denoised_mid) to the truth,
        # the rest against the truth alone (0 = the truth alone).
        path_weight = getattr(Config, "DDMM_PATH_WEIGHT", 0.0)
        if isinstance(path_weight, (list, tuple)):
            path_weight = path_weight[self.level]
        path_weight = float(path_weight or 0.0)
        denoised_dirty, dirty_losses, is_real_inferred_dirty = self.denoise_and_reconstruct(
            center, input_sequence, all_sentence_bos_probs, t_dirty, dirty_share,
            token_ids=token_ids,
            num_sentences_per_doc=num_sentences_per_doc,
            previous_denoised=denoised_mid if path_weight > 0 else None,
            path_weight=path_weight if path_weight > 0 else None,
            original_position=original_position,
            clean=False,
            fake_negatives=fake_negatives,
            self_cond=dirty_self_cond,
            self_cond_keep=sc_keep,
            x0_target=fm_source if dirty_flow else None,
            compute_flow_loss=dirty_flow,
            detach_targets=detach,
            gate_codes=gate_codes,
            gate_ids=window_ids,
            extra_negatives=dirty_extras,
            flow_mid_weight=mid_weight.detach() if dirty_flow_gate else None,
            flow_fresh=fresh if dirty_flow_gate else None,
            return_identifiable=(self.level > 0 and dirty_if_w > 0),
        )
        dirty_ident = dirty_losses.pop("_identifiable", None)
        dirty_edit_metrics = {}
        if edit_codes is not None and edit_valid is not None and (dirty_edit_on or clean_edit_on):
            with torch.no_grad():
                true_dirty_c = self.as_children(input_sequence.detach())
                share_u = splitter_existence_share[:, ::self.k].detach()
                real_slot = share_u > 0
                if target_ids is not None:
                    real_slot = real_slot & (target_ids >= 0)
                admitted_k = edit_valid & real_slot.unsqueeze(-1)
                covered_slot = admitted_k.any(dim=-1)
                true_n = F.normalize(true_dirty_c.float(), p=2, dim=-1)
                te_cos = (true_n.unsqueeze(2) * edit_codes.float()).sum(-1).clamp(-1.0, 1.0)
                te_deg = torch.rad2deg(torch.acos(te_cos))
                if dirty_edit_on:
                    den_dirty_c = self.as_children(denoised_dirty.detach())
                    pred_n = F.normalize(den_dirty_c.float(), p=2, dim=-1)
                    dirty_edit_metrics["metric_dirty_edit_admitted"] = admitted_k.float().sum().detach()
                    dirty_edit_metrics["metric_dirty_edit_slot_share"] = (
                        covered_slot.float().sum() / real_slot.float().sum().clamp_min(1.0)
                    ).detach()
                    if bool(admitted_k.any()):
                        dirty_edit_metrics["metric_dirty_edit_angle_deg"] = (
                            (te_deg * admitted_k.float()).sum() / admitted_k.float().sum().clamp_min(1.0)
                        ).detach()
                    if bool(admitted_k[..., 0].any()):
                        dirty_edit_metrics["metric_dirty_edit_angle_fine_deg"] = (
                            (te_deg[..., 0] * admitted_k[..., 0].float()).sum()
                            / admitted_k[..., 0].float().sum().clamp_min(1.0)
                        ).detach()
                    if edit_codes.shape[2] > 1 and bool(admitted_k[..., 1].any()):
                        dirty_edit_metrics["metric_dirty_edit_angle_alt_deg"] = (
                            (te_deg[..., 1] * admitted_k[..., 1].float()).sum()
                            / admitted_k[..., 1].float().sum().clamp_min(1.0)
                        ).detach()
                    if bool(covered_slot.any()):
                        pt_cos = (pred_n * true_n).sum(-1)
                        pe_cos = (pred_n.unsqueeze(2) * edit_codes.float()).sum(-1).masked_fill(~admitted_k, -2.0)
                        edit_wins = (pe_cos.amax(dim=-1) > pt_cos) & covered_slot
                        dirty_edit_metrics["metric_dirty_edit_nearer_than_true"] = (
                            edit_wins.float().sum() / covered_slot.float().sum().clamp_min(1.0)
                        ).detach()
                        max_t_ed = float(self._level_setting("TERMINAL_INTERFACE_MAX_T", 0.20) or 0.20)
                        cov_low = covered_slot & (t_dirty.detach() <= max_t_ed).unsqueeze(1)
                        if bool(cov_low.any()):
                            dirty_edit_metrics["metric_dirty_edit_nearer_low_t"] = (
                                (edit_wins & cov_low).float().sum() / cov_low.float().sum().clamp_min(1.0)
                            ).detach()
                if clean_edit_on:
                    den_clean_c = self.as_children(denoised_clean[:input_sequence.shape[0]].detach())
                    cpred_n = F.normalize(den_clean_c.float(), p=2, dim=-1)
                    dirty_edit_metrics["metric_clean_edit_admitted"] = admitted_k.float().sum().detach()
                    if bool(covered_slot.any()):
                        cpt_cos = (cpred_n * true_n).sum(-1)
                        cpe_cos = (cpred_n.unsqueeze(2) * edit_codes.float()).sum(-1).masked_fill(~admitted_k, -2.0)
                        cedit_wins = (cpe_cos.amax(dim=-1) > cpt_cos) & covered_slot
                        dirty_edit_metrics["metric_clean_edit_nearer_than_true"] = (
                            cedit_wins.float().sum() / covered_slot.float().sum().clamp_min(1.0)
                        ).detach()

        interface_sequence_loss = clean_compressed.new_zeros(())
        interface_existence_loss = clean_compressed.new_zeros(())
        interface_metrics = {}
        if self.level > 0 and Config.INTERFACE_CONSISTENCY_WEIGHT[self.level] > 0:
            # Sample the children generation would keep (this level's inferred existence),
            # never padding rows (their "true child code" is a zero vector).
            # Per child: at k > 1 a predicted child is its k decoded tokens.
            pred_children, true_children = self.as_children(denoised_clean), self.as_children(input_sequence)
            real_rows = (true_children.detach().abs().sum(-1) > 0).to(is_real_inferred.dtype)
            interface_sequence_loss, interface_existence_loss, interface_metrics = (
                self.calculate_interface_consistency_loss(
                    pred_children, true_children, is_real_inferred[:, ::self.k].detach() * real_rows, bank=bank,
                    displaced=margin_moved,
                )
            )

        dirty_interface_sequence_loss = clean_compressed.new_zeros(())
        dirty_interface_existence_loss = clean_compressed.new_zeros(())
        dirty_interface_metrics = {}
        if self.level > 0 and dirty_if_w > 0:
            pred_dirty_children = self.as_children(denoised_dirty)
            true_dirty_children = self.as_children(input_sequence)
            real_rows_d = (true_dirty_children.detach().abs().sum(-1) > 0).to(is_real_inferred_dirty.dtype)
            win_gate = mid_weight.detach().to(is_real_inferred_dirty.dtype)
            gate_p = float(getattr(Config, "SEQUENCE_RECON_T_GATE_POWER", 0.0))
            if gate_p != 0.0:
                win_gate = win_gate * ((1.0 - t_dirty.detach().clamp(0.0, 1.0)).clamp_min(0.0) ** gate_p).to(win_gate.dtype)
            if dirty_ident is not None:
                win_gate = win_gate * dirty_ident.detach().to(win_gate.dtype)
            dirty_pos_weights = is_real_inferred_dirty[:, ::self.k].detach() * real_rows_d * win_gate.unsqueeze(1)
            dirty_train_child = bool(self._level_setting("DIRTY_INTERFACE_TRAIN_CHILD", False))
            dirty_interface_sequence_loss, dirty_interface_existence_loss, raw_dirty_if_metrics = (
                self.calculate_interface_consistency_loss(
                    pred_dirty_children, true_dirty_children, dirty_pos_weights, bank=bank, displaced=None,
                    train_child=dirty_train_child,
                )
            )
            for mk, mv in raw_dirty_if_metrics.items():
                if mk.startswith("metric_"):
                    dirty_interface_metrics["metric_dirty_" + mk[len("metric_"):]] = mv

        term_if_w = float(self._level_setting("TERMINAL_INTERFACE_WEIGHT", 0.0) or 0.0)
        terminal_interface_sequence_loss = clean_compressed.new_zeros(())
        terminal_interface_existence_loss = clean_compressed.new_zeros(())
        terminal_interface_metrics = {}
        if self.level > 0 and term_if_w > 0:
            terminal_interface_sequence_loss, terminal_interface_existence_loss, terminal_interface_metrics = (
                self.calculate_terminal_interface_loss(
                    denoised_dirty, is_real_inferred_dirty, t_dirty, input_sequence, bank,
                    child_time_token=child_time_token,
                )
            )
        elif child_time_token is not None:
            terminal_interface_sequence_loss = terminal_interface_sequence_loss + child_time_token.sum() * 0.0

        # Auxiliary decoder rows (Config.AUX_DECODE_SHARE; calculate_aux_decode_losses).
        # Not in the sample prints' forward (aux_rows_off): nothing is learnt from it. The switch is
        # explicit, not "is a gradient enabled": a level-wide gradient checkpoint runs the real
        # forward without one first, and both of its passes must return the same terms.
        aux_decode_losses = {}
        if float(self._level_setting("AUX_DECODE_SHARE", 0.0) or 0.0) > 0 and not self.aux_rows_off:
            aux_decode_losses = self.calculate_aux_decode_losses(
                gate_codes, input_sequence, all_sentence_bos_probs, splitter_existence_share,
                token_ids, original_position, window_ids, bank, fake_negatives,
                t_dirty, recompressed if Config.USE_SELF_COND else None, sc_keep)

        # MLM robustness on the (near-clean) denoised reconstruction.
        denoised_mlm_loss = None
        if use_mlm:
            denoised_mlm_loss = self.calculate_mlm_loss(
                denoised_clean,
                is_real_inferred,
                splitter_existence_share,
                doc_sequences,
                is_real_doc_position_boolean,
                original_position,
                replacement_prob=0.2,
                num_negatives=100,
                fake_negatives=fake_negatives,
                doc_content_ids=doc_token_ids,
            )

        # Coverage loss: encourages spread of compressed vectors on the sphere. Only the
        # filled part of the queue participates (zero rows would corrupt the NN search): the
        # whole buffer is passed with a mask of its filled (non-zero) rows. A slice by the
        # fill count made torch.compile recompile this frame at every new count until it hit
        # the recompile limit and ran the rest of the run uncompiled.
        # READ-ONLY here: the queue is *not* mutated inside this forward, because under
        # gradient checkpointing this function is recomputed during backward; mutating
        # the queue/count here would make the recompute see a different count than the
        # original forward (shape mismatch). We stash this batch's vectors and push them
        # after backward (PlZonkey.training_step -> push_clean_to_queue).
        clean_uniformity = None
        if Config.COVERAGE_WEIGHT[self.level] != 0:
            # COVERAGE_SKIP_SAME_TEXT: a window with the same content id (same owned text) is never
            # the nearest neighbour (utils/helper_functions.compute_improved_coverage_loss).
            same_text = bool(getattr(Config, "COVERAGE_SKIP_SAME_TEXT", False)) and window_ids is not None
            clean_uniformity = compute_improved_coverage_loss(
                clean_compressed, doc_ids=doc_ids,
                memory_queue=self._drifting_queue,
                memory_valid=self._drifting_queue.abs().amax(dim=-1) > 0,
                content_ids=window_ids if same_text else None,
                memory_ids=self._drifting_queue_ids if same_text else None,
            )
        # Isotropy term (Config.ISOTROPY_WEIGHT): the codes of different texts spread over the
        # directions of the sphere. Same read-only use of the queue as the coverage loss. With
        # the weight off the measure is still logged on diagnostics steps.
        iso_w = float(self._level_setting("ISOTROPY_WEIGHT", 0.0) or 0.0)
        isotropy_loss, code_directions = None, None
        if iso_w != 0.0 or self.diagnostics_this_step:
            with torch.set_grad_enabled(iso_w != 0.0 and torch.is_grad_enabled()):
                isotropy_loss, code_directions = compute_isotropy_loss(
                    clean_compressed,
                    memory_queue=self._drifting_queue,
                    memory_valid=self._drifting_queue.abs().amax(dim=-1) > 0,
                    content_ids=window_ids,
                    memory_ids=self._drifting_queue_ids if window_ids is not None else None,
                    floor=self._level_setting("ISOTROPY_FLOOR", None),
                )
        self._pending_clean_for_queue = clean_compressed.detach()
        self._pending_ids_for_queue = window_ids.detach() if window_ids is not None else None

        fake_negatives_for_upper = self._chimeric_negatives(input_sequence)

        # Combine and rename losses. The "fm_*" terms (the flow-matching denoiser
        # pass) reuse the old DIRTY_* config weights so existing config files keep
        # working unchanged.
        flow_w = Config.FLOW_VELOCITY_WEIGHT[self.level]
        losses = {}
        if clean_uniformity is not None:
            losses["coverage_loss"] = clean_uniformity * Config.COVERAGE_WEIGHT[self.level]
        if isotropy_loss is not None and iso_w != 0.0:
            losses["reg_isotropy_loss"] = isotropy_loss * iso_w
        if code_directions is not None:
            losses["metric_code_directions"] = code_directions
        losses["clean_bos_loss"] = clean_losses["bos_loss"]
        if "layer_bos_loss" in clean_losses:
            losses["layer_clean_bos_loss"] = clean_losses["layer_bos_loss"]
        if mlm_loss is not None:
            losses["clean_mlm_loss"] = mlm_loss * Config.MLM_WEIGHT[self.level]
        losses["clean_reconstruction_loss"] = clean_losses["reconstruction_loss"] * Config.CLEAN_RECONSTRUCTION_WEIGHT[self.level]
        if "stitcher_position_loss" in clean_losses:
            losses["clean_stitcher_position_loss"] = clean_losses["stitcher_position_loss"]
        if "stitcher_sequence_loss" in clean_losses:
            losses["clean_stitcher_sequence_loss"] = clean_losses["stitcher_sequence_loss"]
        if fm_losses is not None:
            losses["fm_bos_loss"] = fm_losses["bos_loss"]
            if "layer_bos_loss" in fm_losses:
                losses["layer_fm_bos_loss"] = fm_losses["layer_bos_loss"]
            losses["fm_reconstruction_loss"] = fm_losses["reconstruction_loss"] * Config.DIRTY_RECONSTRUCTION_WEIGHT[self.level]
            losses["fm_flow_velocity_loss"] = fm_losses["flow_velocity_loss"] * flow_w
        if denoised_mlm_loss is not None:
            losses["fm_mlm_loss"] = denoised_mlm_loss * Config.DIRTY_MLM_WEIGHT[self.level]
        losses["dirty_bos_loss"] = dirty_losses["bos_loss"]
        if "layer_bos_loss" in dirty_losses:
            losses["layer_dirty_bos_loss"] = dirty_losses["layer_bos_loss"]
        losses["dirty_reconstruction_loss"] = dirty_losses["reconstruction_loss"] * Config.DIRTY_RECONSTRUCTION_WEIGHT[self.level]
        if "flow_velocity_loss" in dirty_losses:
            losses["dirty_flow_velocity_loss"] = dirty_losses["flow_velocity_loss"] * flow_w
        if self.level > 0:
            interface_weight = Config.INTERFACE_CONSISTENCY_WEIGHT[self.level]
            losses["interface_sequence_loss"] = interface_sequence_loss * interface_weight
            losses["interface_existence_loss"] = interface_existence_loss * interface_weight
            if dirty_if_w > 0:
                losses["dirty_interface_sequence_loss"] = dirty_interface_sequence_loss * dirty_if_w
                losses["dirty_interface_existence_loss"] = dirty_interface_existence_loss * dirty_if_w
                losses.update(dirty_interface_metrics)
            if term_if_w > 0:
                losses["dirty_interface_terminal_sequence_loss"] = terminal_interface_sequence_loss * term_if_w
                losses["dirty_interface_terminal_existence_loss"] = terminal_interface_existence_loss * term_if_w
                losses.update(terminal_interface_metrics)
            elif child_time_token is not None:
                losses["dirty_interface_terminal_sequence_loss"] = terminal_interface_sequence_loss * 0.0
        if ar_out is not None:
            # "ar_*" terms: added on top of the level's mean and left out of loss/progress
            # (models/zonkey.py, EXTRA_LOSS_PREFIXES).
            ar_loss, ar_rec_sequence, ar_rec_existence, ar_metrics = ar_out
            losses["ar_loss"] = ar_loss * self.ar_weight
            ar_rec_weight = float(self._level_setting("AR_RECONSTRUCTION_WEIGHT", 0.0) or 0.0)
            if ar_rec_weight > 0:
                losses["ar_reconstruction_loss"] = ar_rec_sequence * ar_rec_weight
                losses["ar_existence_loss"] = ar_rec_existence * ar_rec_weight
            losses.update(ar_metrics)
        # "aux_decode_*" terms: extras like the "ar_*" ones (models/zonkey.py, EXTRA_LOSS_PREFIXES).
        losses.update(aux_decode_losses)

        # loss/progress (PlZonkey): the same sum as loss/total, with the terms whose difficulty
        # or weight rises as the model improves replaced by a fixed-task version, logged here as
        # metric_progress_<term> with the same scale as <term>: reconstructions without the
        # identifiability gate and without the extra negatives, and the interface losses with
        # p and right_pick replaced by 1.
        progress_scale = {
            "clean_reconstruction_loss": (clean_losses, Config.CLEAN_RECONSTRUCTION_WEIGHT[self.level]),
            "fm_reconstruction_loss": (fm_losses, Config.DIRTY_RECONSTRUCTION_WEIGHT[self.level]),
            "dirty_reconstruction_loss": (dirty_losses, Config.DIRTY_RECONSTRUCTION_WEIGHT[self.level]),
        }
        for name, (pass_losses, scale) in progress_scale.items():
            if pass_losses is not None and "progress_reconstruction_loss" in pass_losses:
                losses["metric_progress_" + name] = pass_losses["progress_reconstruction_loss"] * scale
        if dirty_losses is not None and "progress_flow_velocity_loss" in dirty_losses:
            losses["metric_progress_dirty_flow_velocity_loss"] = dirty_losses["progress_flow_velocity_loss"] * flow_w
        for name in ("interface_sequence_loss", "interface_existence_loss"):
            value = interface_metrics.pop("progress_" + name, None)
            if value is not None and self.level > 0:
                losses["metric_progress_" + name] = value * Config.INTERFACE_CONSISTENCY_WEIGHT[self.level]

        for metric_name, metric_value in clean_losses.items():
            if metric_name.startswith("metric_"):
                losses[metric_name] = metric_value
        if fm_losses is not None and "metric_identifiable" in fm_losses:
            losses["metric_fm_identifiable"] = fm_losses["metric_identifiable"]
        if "metric_identifiable" in dirty_losses:
            losses["metric_dirty_identifiable"] = dirty_losses["metric_identifiable"]
        if "metric_path_ce" in dirty_losses:
            losses["metric_dirty_path_ce"] = dirty_losses["metric_path_ce"]
            losses["metric_dirty_path_t"] = dirty_losses["metric_path_t"]
        losses.update(dirty_edit_metrics)
        losses.update(interface_metrics)
        if self.diagnostics_this_step:
            with torch.no_grad():
                label = self.bos_probs_to_inferred_real_position(all_sentence_bos_probs)
                losses.update(self._code_diagnostics(clean_compressed.detach(), input_sequence, label, token_ids))

        return denoised_clean[:input_sequence.shape[0]], upward_compressed, losses, is_real_inferred, fake_negatives_for_upper
    
    def bos_probs_to_inferred_real_position(self, bos_probs: torch.Tensor) -> torch.Tensor:
        # Clamp bos_probs to minimum to prevent float32 precision loss in cumsum
        # When bos_prob is tiny (e.g. 1e-8), log1p(-bos_prob) ≈ -1e-8 which is smaller
        # than float32 precision can represent when added to cumsum values like -3.5
        bos_probs_clamped = torch.clamp(bos_probs, min=Config.EPS)
        cum_not_bos = torch.exp(torch.cumsum(torch.log1p(-bos_probs_clamped), dim=1))
        is_real_inferred = cum_not_bos / cum_not_bos[:, 0].unsqueeze(1)
        # EXISTENCE_MIN: the smallest existence a position can have (label, estimate, and the
        # weight the Compressor and Denoiser attend with). Its own setting because Config.EPS is
        # also the optimizers' epsilon. The ownership shares have their own clamp (1e-4 per
        # boundary, SOFT_BOUNDARY_SHARE in the Splitter).
        floor = float(getattr(Config, "EXISTENCE_MIN", None) or Config.EPS)
        return torch.clamp(is_real_inferred, min=floor, max=1-Config.EPS)
    
    def forward(self, input_sequence: torch.Tensor, is_real_doc_position_boolean: torch.Tensor,
                token_ids: Optional[torch.Tensor] = None, mlm_only: Optional[bool] = False,
                fake_negatives: Optional[torch.Tensor] = None,
                child_spans: Optional[torch.Tensor] = None,
                child_ids: Optional[torch.Tensor] = None,
                child_time_token: Optional[torch.Tensor] = None) -> torch.Tensor:
        # child_spans [docs, T, 2]: character range [a, b) owned by each input position (None
        # at level 0, where position p is character p). child_ids [docs, T]: content id of each
        # input position (None at level 0). Both come from the level below.
        # With k > 1 tokens per child the inputs arrive per child ([docs, C, k*d]) and every
        # position below is a token: child c is tokens c*k .. c*k+k-1. The child-level codes and
        # ids are kept for the interface bank (it compares whole child codes).
        self._child_level = None
        if self.k > 1:
            docs, C = input_sequence.shape[0], input_sequence.shape[1]
            self._child_level = (input_sequence, is_real_doc_position_boolean, child_ids)
            input_sequence = input_sequence.reshape(docs, C * self.k, self.d_model)
            is_real_doc_position_boolean = is_real_doc_position_boolean.repeat_interleave(self.k, dim=1)
            if child_spans is not None:
                child_spans = child_spans.repeat_interleave(self.k, dim=1)
            if child_ids is not None:
                sub = (torch.arange(C * self.k, device=child_ids.device) % self.k).unsqueeze(0)
                rep = child_ids.repeat_interleave(self.k, dim=1)
                child_ids = torch.where(rep >= 0, rep * self.k + sub, rep)   # token id: (child, sub-index)
            fake_negatives = None   # whole child codes; this level's targets are child tokens
        (
            all_sentence_vectors,
            all_sentence_bos_probs,
            all_sentence_is_real,
            all_p_exist_share,
            bos_per_position,
            num_sentences_per_doc,
            all_tokens,
            original_position,
            patch_loss,
            short_sentence_loss,
            all_bos_starts,
            all_owned_end,
        ) = self.segment_splitter(
            input_sequence,
            is_real_doc_position_boolean,
            input_tokens=token_ids,
        )
        logit_band = self.segment_splitter.last_logit_band   # Config.BOS_LOGIT_BAND, else None

        is_real_inferred = self.bos_probs_to_inferred_real_position(all_sentence_bos_probs) #with learning on the bos probs
        # MISSED_BOUNDARY: the decoding module's existence label is built as if every boundary were
        # missed with probability s (s behind one certain boundary, s^2 behind two), the same
        # existence the ownership shares use; past the text it stops at MAX_BOS_PROB, the most the
        # decoding head can give. The Compressor above reads the Splitter's own.
        label_bos_probs = self.segment_splitter.missed_boundary_probs(all_sentence_bos_probs, all_sentence_is_real)

        # Character range each kept window owns and its content id (utils/content_id.py).
        doc_of_window = original_position[:, 0, 0]
        if child_spans is None:
            span_a, span_b = all_bos_starts, all_owned_end
        else:
            span_a = child_spans[doc_of_window, all_bos_starts, 0]
            span_b = child_spans[doc_of_window, all_owned_end - 1, 1]
        window_ids = span_content_id(self._batch_prefix_hash, self._pow_table, doc_of_window,
                                     span_a, span_b, Config.MAX_DOC_LENGTHS[0])

        # This level's input codes (whole children) and their ids, for the level above's
        # vocabulary (C4c).
        if self._child_level is not None and self._child_level[2] is not None:
            c_codes, c_real, c_ids = self._child_level
            self._last_doc_codes = F.normalize(c_codes[c_real.bool()].detach().float(), p=2, dim=-1)
            self._last_doc_ids = c_ids[c_real.bool()].detach()
        elif child_ids is not None:
            real_in = is_real_doc_position_boolean.bool()
            self._last_doc_codes = F.normalize(input_sequence[real_in].detach().float(), p=2, dim=-1)
            self._last_doc_ids = child_ids[real_in].detach()
        else:
            self._last_doc_codes, self._last_doc_ids = None, None

        self._build_edit_bank(
            all_sentence_vectors,
            is_real_inferred,
            all_p_exist_share,
            all_bos_starts,
            all_owned_end,
            all_tokens,
            child_ids,
            original_position,
            num_sentences_per_doc,
            bool(mlm_only),
        )

        if self.frozen:
            # Its parent still receives the same kinds of negatives as during joint training.
            with torch.no_grad():
                normalized = self.norm_tokens(all_sentence_vectors)
                compressed = self.compress(normalized, is_real_inferred)
                negatives = self._chimeric_negatives(normalized)
            self._pending_clean_for_queue = compressed.detach()
            self._pending_ids_for_queue = window_ids.detach()
            packed, is_real, span_out, id_out = self._pack_for_next_level(
                compressed, num_sentences_per_doc, span_a, span_b, window_ids,
                window_share=all_p_exist_share, owned_tokens=(all_owned_end - all_bos_starts))
            return None, is_real_inferred, packed, {}, None, is_real, negatives, span_out, id_out
        # Config.ONE_LEVEL_GRADIENTS: the existence of the codes passed up, from the BOS classifier
        # run again on a detached copy of the input (training_forward compresses with it), so the
        # level above trains this level's splitter and compressor but nothing below them.
        # In principle this needs no second pass: one forward, with the gradient of the level above
        # stopped at this level's input. PyTorch cannot express that (a gradient stopped for some
        # losses and not for others on the same graph): https://github.com/pytorch/pytorch/issues/175165
        # So the cost is one more Compressor pass and one more classifier pass at this level.
        upward_is_real = None
        if ((self.limit_gradients or Config.ONE_LEVEL_GRADIENTS) and 0 < self.level < Config.AGENT_LEVELS - 1
                and not mlm_only and input_sequence.requires_grad and torch.is_grad_enabled()):
            bos_up, _ = self.segment_splitter.bos_probabilities(input_sequence.detach(), is_real_doc_position_boolean)
            upward_is_real = self.bos_probs_to_inferred_real_position(
                self.segment_splitter.window_bos_probs(bos_up, original_position, all_sentence_is_real))
        denoised, compressed, losses, denoised_is_real_inferred, fake_negatives_for_upper = self.training_forward(
            all_sentence_vectors,
            is_real_inferred,
            label_bos_probs,
            all_p_exist_share,
            token_ids=all_tokens,
            num_sentences_per_doc=num_sentences_per_doc,
            original_position=original_position,
            doc_sequences=input_sequence,
            is_real_doc_position_boolean=is_real_doc_position_boolean,
            mlm_only=mlm_only,
            fake_negatives=fake_negatives,
            window_ids=window_ids,
            child_ids=child_ids,
            upward_is_real=upward_is_real,
            doc_token_ids=token_ids if self.level == 0 else None,
            child_time_token=child_time_token)
        if mlm_only:
            return None, None, None, losses, None, None, None, None, None


        # Documents with text that got no unit: the batch's window cap (MAX_SEQUENCES_PER_BATCH)
        # was reached before them (the Splitter stops at the first document that does not fit).
        docs_with_text = (is_real_doc_position_boolean.float().sum(dim=1) > 0).sum()
        num_actual_docs = torch.count_nonzero(num_sentences_per_doc) 
        num_sentences_per_doc = num_sentences_per_doc[0:num_actual_docs]
        input_sequence = input_sequence[0:num_actual_docs]
        losses["metric_docs_dropped"] = (docs_with_text - num_actual_docs).float().detach()
        # Children per unit as realised in this batch (crop ends cut the last unit short, so on
        # short crops this is below k / avg_bos_prob, the length on running text).
        kept_children = is_real_doc_position_boolean[0:num_actual_docs].float().sum() / self.k
        losses["metric_children_per_unit"] = (kept_children / num_sentences_per_doc.sum().clamp_min(1)).detach()

        stitched_docs = None
        null_losses = getattr(Config, "STITCHER", True) and getattr(Config, "STITCHER_NULL_LOSSES", True) and self.k == 1
        if null_losses:
            stitched_docs, total_position_loss, total_sequence_loss = self.stitcher(all_sentence_vectors, is_real_inferred, num_sentences_per_doc, original_position=original_position, original_input_sequences=all_sentence_vectors,all_p_exist_share=all_p_exist_share,all_tokens=all_tokens, assemble=False)

        losses["avg_bos_prob"] = bos_per_position.detach()
        # Share of the child starts behind a window's first position whose boundary probability is
        # neither near 0 nor near its cap. Under PROBABILISTIC_ATTENTION "expectation" a code holds of the text
        # behind a boundary what the boundary's probability leaves (1 - p): an undecided boundary
        # is the one way left to write the next unit into a code.
        with torch.no_grad():
            later_starts = all_sentence_bos_probs[:, self.k::self.k]
            later_real = all_sentence_is_real[:, self.k::self.k] > 0
            undecided = (later_starts > 0.1) & (later_starts < 0.9) & later_real
            losses["metric_bos_undecided_share"] = (undecided.sum() / later_real.sum().clamp_min(1)).float().detach()
        target_bos = getattr(Config, "TARGET_BOS_PROB", None)
        target_bos = target_bos[self.level] if target_bos is not None and self.level < len(target_bos) else None
        # Per child (avg_bos_prob counts child starts only); default CV / window length in children.
        wanted_bos_prob = float(target_bos) if target_bos is not None else Config.COMPRESSION_VECTORS[self.level] * self.k / Config.MAX_SEQ_LENGTHS[self.level]
        # H-Net ratio loss (eq. 10) with F = stopgrad(G). Centered so the minimum is 0
        # at G = 1/N, unlike the old clamp which scored extra compression as "at target"
        # and then cheapened recon when BOS was high (the opposite Lagrangian).
        G = bos_per_position
        rate_term = str(getattr(Config, "RATE_TERM", "target")).lower()
        if rate_term == "target":
            G_sg = G.detach()  # (named F in the paper; F here would shadow torch.nn.functional)
            N_ratio = 1.0 / max(float(wanted_bos_prob), Config.EPS)
            ratio = (N_ratio / max(N_ratio - 1.0, Config.EPS)) * (
                (N_ratio - 1.0) * G_sg * G + (1.0 - G_sg) * (1.0 - G)
            )
            losses["average_bos_loss"] = (ratio - 1.0).clamp_min(0.0) * Config.COMPRESSION_PENALTY[self.level]
        else:
            # A price on boundaries and no target (TARGET_BOS_PROB is not read): every unit of
            # boundary rate costs COMPRESSION_PENALTY. "price": in loss units. "relative_price":
            # times this level's own reconstruction loss (the fixed-task one of loss/progress,
            # detached), so the price shrinks with the loss as the model learns and the number is
            # dimensionless. That is the pressure the code had until 2026-09-01, when the quality
            # losses were multiplied by (rate + 0.1) / (C/L + 0.1).
            assert rate_term in ("price", "relative_price"), f"RATE_TERM {rate_term!r}: expected 'target', 'price' or 'relative_price'"
            price = float(Config.COMPRESSION_PENALTY[self.level]) * float(getattr(Config, "RATE_PRICE_SCALE", 1.0))
            if rate_term == "relative_price":
                ref = losses.get("metric_progress_clean_reconstruction_loss", losses.get("clean_reconstruction_loss"))
                ref = ref if torch.is_tensor(ref) else ref.tensor
                ref = ref.detach().float().mean()
                losses["metric_rate_price"] = price * ref
                price = price * ref
            # RATE_PRICE_POWER p (one number or one per level; None / 1: a constant price per
            # boundary, the term above). With p > 1 the price of one more boundary follows the
            # level's compression x = k / (C * rate), counted in vectors:
            #     COMPRESSION_PENALTY * (RATE_PRICE_REFERENCE / x) ** (p - 1)
            # so COMPRESSION_PENALTY is the price per boundary at a compression of
            # RATE_PRICE_REFERENCE (2x), a boundary costs more below that and less beyond it.
            # The term rises with the rate everywhere: a price, not a target.
            power = getattr(Config, "RATE_PRICE_POWER", None)
            if isinstance(power, (list, tuple)):
                power = power[self.level] if self.level < len(power) else power[-1]
            power = 1.0 if power is None else float(power)
            if power != 1.0:
                reference = float(getattr(Config, "RATE_PRICE_REFERENCE", 2.0))
                vectors_per_child_token = G * (Config.COMPRESSION_VECTORS[self.level] / self.k)   # 1 / compression
                losses["average_bos_loss"] = price * G * (reference * vectors_per_child_token) ** (power - 1.0) / power
            else:
                losses["average_bos_loss"] = price * G

        losses["patch_loss"] = patch_loss*10
        losses["short_sentence_loss"] = short_sentence_loss*10
        if logit_band is not None:
            # Config.BOS_LOGIT_BAND: "reg_" is an extra term (models/zonkey.py EXTRA_LOSS_PREFIXES):
            # it does not change the other terms' weights and stays out of loss/progress.
            losses["reg_bos_logit_loss"] = logit_band[0]
            losses["metric_bos_logit_above_band"] = logit_band[1]
            losses["metric_bos_logit_below_band"] = logit_band[2]
            losses["metric_bos_logit_above_band_depth"] = logit_band[3]    # mean logits past the edge
            losses["metric_bos_logit_below_band_depth"] = logit_band[4]
        if null_losses:
            losses["null_position_loss"] = total_position_loss
            losses["null_sequence_loss"] = total_sequence_loss

        compressed, is_real, span_out, id_out = self._pack_for_next_level(
            compressed, num_sentences_per_doc, span_a, span_b, window_ids,
            window_share=all_p_exist_share, owned_tokens=(all_owned_end - all_bos_starts))
        # span_out / id_out are the next level's child_spans / child_ids.
        return denoised, is_real_inferred, compressed, losses, stitched_docs, is_real, fake_negatives_for_upper, span_out, id_out

    def _chimeric_negatives(self, input_sequence):
        # Create fake negatives for the level above: shuffle input vectors across
        # sequences at each position, then compress to get chimeric compressed vectors.
        # E.g. at level 0 this shuffles chars to make fake words for level 1. The top level
        # has no level above to use them, so it skips this.
        num_fake = Config.NUM_FAKE_NEGATIVES[self.level]
        batch_size_c = input_sequence.shape[0]
        if num_fake > 0 and batch_size_c > 1 and self.level < Config.AGENT_LEVELS - 1:
            num_fake = min(num_fake, batch_size_c)
            seq_len_c = input_sequence.shape[1]
            device = input_sequence.device
            pos_range = torch.arange(seq_len_c, device=device)
            perm = torch.stack([torch.randperm(batch_size_c, device=device)[:num_fake] for _ in range(seq_len_c)], dim=1)
            pos_expanded = pos_range.unsqueeze(0).expand(num_fake, -1)
            chimeric_input = input_sequence[perm, pos_expanded]
            with torch.no_grad():
                # The fake word's extent, like every real window's, from the Splitter. (Until
                # 2026-12-03 it came from the decoding module's boundary head, which is trained on
                # the Denoiser's output, not on input vectors.)
                chimeric_bos_probs, _ = self.segment_splitter.bos_probabilities(
                    chimeric_input, torch.ones(num_fake, seq_len_c, device=device, dtype=chimeric_input.dtype))
                chimeric_is_real = self.bos_probs_to_inferred_real_position(chimeric_bos_probs)
                chimeric_compressed = self.compress(chimeric_input, chimeric_is_real)
                return chimeric_compressed.view(num_fake, -1).detach()
        return None

    def _pack_for_next_level(self, compressed, num_sentences_per_doc, span_a, span_b, window_ids,
                             window_share=None, owned_tokens=None):
        """Windows' codes [windows, CV, d] -> per document [docs, MAX_DOC_LENGTHS[level+1], CV*d]
        with their existence, character spans and content ids (the next level's input)."""
        num_actual_docs = torch.count_nonzero(num_sentences_per_doc)
        num_sentences_per_doc = num_sentences_per_doc[0:num_actual_docs]
        num_docs = num_sentences_per_doc.shape[0]
        max_sentences = Config.MAX_DOC_LENGTHS[self.level+1]

        feature_dim = compressed.shape[1] * compressed.shape[2]
        compressed_flat = compressed.view(-1, feature_dim)
        compressed_out = compressed.new_zeros(num_docs, max_sentences, feature_dim)
        is_real_out = compressed.new_zeros(num_docs, max_sentences)
        span_out = torch.zeros(num_docs, max_sentences, 2, dtype=torch.long, device=compressed.device)
        id_out = torch.full((num_docs, max_sentences), -1, dtype=torch.long, device=compressed.device)
        share_out = None
        owned_out = None
        if window_share is not None and owned_tokens is not None:
            ws_det = window_share.detach()
            ot_det = owned_tokens.detach().long()
            share_out = ws_det.new_zeros(num_docs, max_sentences, ws_det.shape[1])
            owned_out = torch.zeros(num_docs, max_sentences, dtype=torch.long, device=compressed.device)

        i = 0
        for doc_idx, s in enumerate(num_sentences_per_doc):
            s_original = s.item()
            s_int = min(s_original, max_sentences)

            if s_int > 0:
                end = i + s_int
                compressed_out[doc_idx, :s_int] = compressed_flat[i:end]
                is_real_out[doc_idx, :s_int] = 1.0
                span_out[doc_idx, :s_int, 0] = span_a[i:end]
                span_out[doc_idx, :s_int, 1] = span_b[i:end]
                id_out[doc_idx, :s_int] = window_ids[i:end]
                if share_out is not None:
                    share_out[doc_idx, :s_int] = ws_det[i:end]
                    owned_out[doc_idx, :s_int] = ot_det[i:end]

            i += s_original
        self._last_packed_spans = span_out.detach()
        self._last_packed_share = share_out
        self._last_packed_owned_len = owned_out
        return compressed_out, is_real_out, span_out, id_out

    def _level_setting(self, name: str, default):
        """This level's entry of a per-level Config list (or the scalar itself), or `default` when unset."""
        values = getattr(Config, name, None)
        if values is None:
            return default
        if not isinstance(values, (list, tuple)):
            return values
        if self.level >= len(values) or values[self.level] is None:
            return default
        return values[self.level]

    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 1,
        num_diffusion_steps: Optional[int] = None,
        max_length: Optional[int] = None,
        noise_level: float = 1.0,
        fixed_vectors: Optional[torch.Tensor] = None,
        fixed_compressed_vectors: Optional[torch.Tensor] = None,
        is_real_position: Optional[torch.Tensor] = None,
        existance_cutoff: Optional[float] = None,
        treat_as_noisy: bool = False,
        use_self_cond: Optional[bool] = None,
        use_parent_time_token: bool = False,
        refine_children: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # use_self_cond: feed each step's estimate to the next step as the self-condition.
        # None: this level's SAMPLE_SELF_COND (default on); needs Config.USE_SELF_COND.
        # existance_cutoff: the returned mask keeps the positions whose inferred existence is
        # above it. None: Config.GENERATION_EXISTENCE_CUTOFF.
        if existance_cutoff is None:
            existance_cutoff = float(getattr(Config, "GENERATION_EXISTENCE_CUTOFF", 0.1))
        device = Config.DEVICE
        d_model = Config.D_MODEL[self.level]
        compression_vectors = Config.COMPRESSION_VECTORS[self.level]
        
        if isinstance(noise_level, (int, float)):
            noise_level_scalar = noise_level
            noise_level = torch.tensor([noise_level] * batch_size, device=device, dtype=torch.float32)
        elif noise_level.dim() == 0:
            noise_level_scalar = noise_level.item()
            noise_level = noise_level.expand(batch_size)
        else:
            noise_level_scalar = noise_level[0].item() if noise_level.numel() > 0 else 1.0
        
        if max_length is None:
            max_length = Config.MAX_SEQ_LENGTHS[self.level]

        # === Establish the starting point x_t and starting flow-time t_start ===
        # Convention: t = noise fraction (t=0 data, t=1 noise). The ODE integrates
        # t_start -> 0. `noise_level` is the starting noise fraction.
        if fixed_compressed_vectors is not None:
            compressed = fixed_compressed_vectors
            if compressed.dim() == 2:
                batch_size = compressed.shape[0]
                compressed = compressed.view(batch_size, compression_vectors, d_model)
            else:
                batch_size = compressed.shape[0]
            compressed_flat = F.normalize(compressed.reshape(batch_size, -1), p=2, dim=-1) * self.upwards_norm
            compressed = compressed_flat.view(batch_size, compression_vectors, d_model)
            t_start = torch.full((batch_size,), noise_level_scalar, device=device, dtype=compressed.dtype)
            if treat_as_noisy:
                # The input is ALREADY an off-manifold/noisy point at t_start (e.g. an
                # upper level's output): decode it truthfully, don't add fresh noise.
                x_t = compressed
            else:
                x_t = self.add_noise(compressed, t_start) if noise_level_scalar > 0 else compressed
        elif fixed_vectors is not None:
            fixed_vectors = fixed_vectors[:batch_size, :, :]
            fixed_vectors = F.normalize(fixed_vectors, p=2, dim=-1) * self.dim_norm
            is_real_position = is_real_position[:batch_size, :]
            compressed = self.compress(fixed_vectors, is_real_position)
            t_start = torch.full((batch_size,), noise_level_scalar, device=device, dtype=compressed.dtype)
            x_t = self.add_noise(compressed, t_start) if noise_level_scalar > 0 else compressed
        else:
            # Pure generation: start from uniform-on-sphere noise at t_start = noise_level.
            noise = torch.randn(batch_size, compression_vectors, d_model, device=device)
            noise_flat = F.normalize(noise.view(batch_size, -1), p=2, dim=-1) * self.upwards_norm
            x_t = noise_flat.view(batch_size, compression_vectors, d_model)
            t_start = torch.full((batch_size,), noise_level_scalar, device=device, dtype=x_t.dtype)

        # === Sample from t_start down to 0 (data prediction on the sphere) ===
        # The grid is even in schedule position u (u_to_t), the same map training samples
        # through. num_diffusion_steps=None uses this level's SAMPLE_STEPS for a start from pure
        # noise (DIFFUSION_STEPS if unset), scaled by u_start for partial starts; 0 means a
        # single evaluation at t_start. The update between steps is this level's SAMPLER.
        u_start = float(self.t_to_u(torch.tensor([float(noise_level_scalar)], dtype=torch.float64))[0])
        if num_diffusion_steps is None:
            full_steps = self._level_setting("SAMPLE_STEPS", Config.DIFFUSION_STEPS)
            num_diffusion_steps = max(1, int(round(u_start * full_steps)))
        sampler = self._level_setting("SAMPLER", "ode")
        if sampler not in ("ode", "renoise"):
            raise ValueError(f"SAMPLER[{self.level}] must be 'ode' or 'renoise', got {sampler!r}")
        if num_diffusion_steps <= 0:
            # Single denoiser evaluation at t_start (used to decode a known compressed
            # vector, optionally with a little noise, and with parent_time_token when
            # explicitly decoding a code handed down from the parent during generation).
            ptok = self._parent_time_token() if use_parent_time_token else None
            denoised, is_real_inferred = self.compressed_to_denoised(x_t, t_start, time_token=ptok)
        else:
            us = torch.linspace(u_start, 0.0, num_diffusion_steps + 1, dtype=torch.float64)
            ts = self.u_to_t(us).to(device=device, dtype=torch.float32)
            self_cond = None  # first step has no previous estimate (matches training)
            feed_estimate = bool(Config.USE_SELF_COND) and bool(
                self._level_setting("SAMPLE_SELF_COND", True) if use_self_cond is None else use_self_cond)
            ode_below_t = float(self._level_setting("SAMPLE_ODE_BELOW_T", 0.0) or 0.0)
            # SAMPLE_CHILD_REFINE_BELOW_T (levels >= 1): at steps with t at or below it, every child the
            # denoiser predicts (a code of the level below) is first refined by the level below's own
            # denoiser (refine_codes) and only then are the children compressed into this step's estimate.
            # Under uncertainty the denoiser's child is a blend of the children it could be; the level
            # below turns the blend into a code it accepts, so the estimate is the code of valid children
            # and the next state is one this level was trained on. Nothing is retrieved from data.
            refine_below = float(self._level_setting("SAMPLE_CHILD_REFINE_BELOW_T", 0.0) or 0.0)
            refine_t = float(self._level_setting("SAMPLE_CHILD_REFINE_T", 0.35) or 0.0)
            refine_steps = int(self._level_setting("SAMPLE_CHILD_REFINE_STEPS", 4) or 0)
            refine = (refine_children and self.level > 0 and self.k == 1 and refine_below > 0.0
                      and refine_t > 0.0 and refine_steps > 0)
            for step in range(num_diffusion_steps):
                t_cur = ts[step]
                t_next = ts[step + 1]
                t_cur_b = t_cur.expand(batch_size)
                denoised, is_real_inferred = self.compressed_to_denoised(x_t, t_cur_b, self_cond=self_cond)
                if refine and float(t_cur) <= refine_below:
                    denoised = self._refine_children(denoised, is_real_inferred, refine_t, refine_steps, existance_cutoff)
                # Data prediction: re-compress the predicted clean sequence to get x1_hat.
                x1_hat = self.compress(denoised, is_real_inferred)
                if feed_estimate:
                    self_cond = x1_hat  # feed this step's estimate to the next step
                x_t_unit = F.normalize(x_t.reshape(batch_size, -1), p=2, dim=-1)
                x1_unit = F.normalize(x1_hat.reshape(batch_size, -1), p=2, dim=-1)
                use_renoise = (sampler == "renoise") and not (ode_below_t > 0.0 and float(t_cur) <= ode_below_t)
                if use_renoise:
                    # Re-noise this step's estimate to the next noise level with fresh noise:
                    # the next state is "estimate + noise at t_next" with the estimate as the
                    # self-condition, exactly the dirty pass's training input (at any step size),
                    # so the sampler never leaves the states the model was trained on.
                    if float(t_next) > 0:
                        # SAMPLE_RENOISE_SCALE < 1 re-noises less than the label says (a lower
                        # sampling temperature); 1 is the trained state. Below 1 the samples can
                        # collapse onto a few common units, already at 0.8 (measured; see the
                        # warning at SAMPLE_RENOISE_SCALE in configs/default_config.py).
                        scale = float(self._level_setting("SAMPLE_RENOISE_SCALE", 1.0))
                        x_t = self.add_noise(x1_hat, (t_next * scale).expand(batch_size))
                    else:
                        x_t = (x1_unit * self.upwards_norm).view(batch_size, compression_vectors, d_model)
                else:
                    # Integrate the same backward tangent field used by the flow loss.
                    # If x1_hat is exact this equals the old delta_t/t SLERP; unlike endpoint
                    # cosine training, the learned objective now measures this actual field.
                    velocity = self._sphere_log_map(x_t_unit, x1_unit) / t_cur.clamp(min=1e-3)
                    step_tangent = velocity * (t_cur - t_next)
                    x_t = (
                        self._sphere_exp_map(x_t_unit, step_tangent) * self.upwards_norm
                    ).view(batch_size, compression_vectors, d_model)
            # Final clean decode at t=0 for the sharpest token vectors, with the null
            # self-condition token: decoding at t=0 is trained only by the clean pass, which
            # never has a self-condition (the FM pass reaches t=0 in ~0.1% of its samples).
            final_t = torch.zeros(batch_size, device=device)
            denoised, is_real_inferred = self.compressed_to_denoised(x_t, final_t, self_cond=None)

        # The existence the decode itself reported (the same value the old recomputation from
        # `denoised` gave; with BOUNDARY_HEAD_READS_DRAFT the head also needs the draft).
        is_real_inferred_final = is_real_inferred

        existence_mask = (is_real_inferred_final > existance_cutoff).float()

        return denoised, existence_mask, is_real_inferred_final

    @torch.no_grad()
    def refine_codes(self, codes: torch.Tensor, t_start: float, steps: int) -> torch.Tensor:
        """Vectors [n, CV, d] near this level's codes, taken as states at noise label t_start: `steps`
        state-keeping steps down to t = 0 with this level's own denoiser (the update of generate()'s
        'ode' branch; no noise is drawn). Returns the final state [n, CV, d] at this level's code norm:
        the last step's estimate compress(decode(state)), made at a label above zero, where the flow
        loss trains the decode to recompress onto its code (at t = 0 it does not)."""
        n = codes.shape[0]
        cv, d = Config.COMPRESSION_VECTORS[self.level], Config.D_MODEL[self.level]
        x_t = (F.normalize(codes.reshape(n, -1).float(), p=2, dim=-1) * self.upwards_norm).view(n, cv, d)
        u_start = float(self.t_to_u(torch.tensor([float(t_start)], dtype=torch.float64))[0])
        ts = self.u_to_t(torch.linspace(u_start, 0.0, steps + 1, dtype=torch.float64)).to(device=x_t.device, dtype=torch.float32)
        self_cond = None
        for step in range(steps):
            t_cur, t_next = ts[step], ts[step + 1]
            denoised, is_real_inferred = self.compressed_to_denoised(x_t, t_cur.expand(n), self_cond=self_cond)
            x1_hat = self.compress(denoised, is_real_inferred)
            if Config.USE_SELF_COND:
                self_cond = x1_hat
            x_t_unit = F.normalize(x_t.reshape(n, -1), p=2, dim=-1)
            x1_unit = F.normalize(x1_hat.reshape(n, -1), p=2, dim=-1)
            velocity = self._sphere_log_map(x_t_unit, x1_unit) / t_cur.clamp(min=1e-3)
            x_t = (self._sphere_exp_map(x_t_unit, velocity * (t_cur - t_next)) * self.upwards_norm).view(n, cv, d)
        return x_t

    @torch.no_grad()
    def _refine_children(self, denoised: torch.Tensor, is_real_inferred: torch.Tensor, t_start: float, steps: int,
                         existence_cutoff: float) -> torch.Tensor:
        """generate(), SAMPLE_CHILD_REFINE_*: the predicted children [batch, len, D] with every existing
        child (existence above the cutoff) replaced by the level below's refine_codes of it, at the
        child's own length. Positions that do not exist are left as they are."""
        lower = self.previous_layer
        mask = is_real_inferred > existence_cutoff
        if not bool(mask.any()):
            return denoised
        kids = denoised[mask]
        norms = kids.norm(dim=-1, keepdim=True)
        cv, d = Config.COMPRESSION_VECTORS[lower.level], Config.D_MODEL[lower.level]
        refined = lower.refine_codes(kids.reshape(-1, cv, d), t_start, steps)
        out = denoised.clone()
        out[mask] = (F.normalize(refined.reshape(kids.shape[0], -1), p=2, dim=-1) * norms).to(out.dtype)
        return out

    @torch.no_grad()
    def ar_generate(self, num_children: int, prompt: Optional[torch.Tensor] = None,
                    feedback: str = "recompress") -> torch.Tensor:
        """Continue a sequence of child codes with the AR pass (Config.AR_WEIGHT).

        prompt: [n, D] child codes of this level (codes of the level below) in document order;
        None or empty starts a document. At each step the denoiser reads
        [time 0, null self-condition, CLS x CV; the children so far] strictly left to right, as
        in training: it has no code of its own unit in the prompt, only the children before the
        one it predicts, and its last output is the prediction of the next child.

        feedback "recompress": the level below decodes the prediction as in training
        (lower.ar_decode_passes: one pass with its ar_time_token in the time slot, or
        AR_DECODE_PASSES passes) and compresses the last decode again; this code, of the kind
        the AR pass read in training, is appended and returned. "raw": the prediction itself is
        appended.

        Deterministic (no sampling noise). Returns the new children [num_children, D]."""
        assert self.level > 0 and self.k == 1, "the AR pass exists at levels >= 1 with one token per child"
        lower = self.previous_layer
        dev = self.null_self_cond.device
        D = self.d_model
        if prompt is None or prompt.shape[0] == 0:
            ctx = torch.zeros(0, D, device=dev)
        else:
            ctx = self.norm_tokens(prompt.reshape(1, -1, D).to(dev).float())[0]
        room = int(Config.MAX_DOC_LENGTHS[self.level]) - ctx.shape[0]
        num_children = max(0, min(int(num_children), room))
        prefix = self._mlm_denoiser_prefix(1, ctx.dtype)
        t0 = torch.zeros(1, device=dev)
        new = []
        for _ in range(num_children):
            x = torch.cat([prefix, ctx.unsqueeze(0)], dim=1)
            existence = torch.ones(1, x.shape[1], device=dev, dtype=x.dtype)
            pred = self.norm_tokens(self.denoiser(x, existence, causal=True)[:, -1:, :])     # [1, 1, D]
            # What the next step reads. Open design point: neither mode gives it both things.
            #   "raw": the head's own vector. It keeps what the vector says about the units that
            #   follow, but the unit itself stays the blend the head produced: nothing commits
            #   it to one word.
            #   "recompress": the code of the text the level below decoded. The word is
            #   committed, but that text was compressed with nothing behind it, so what the
            #   head's vector said about the following units is gone.
            # A way to have both, not built: give a code's vectors fixed roles in the Compressor
            # (one part reads the unit only, the other also what follows it). The unit part can
            # then be replaced by compress(decode(prediction)), which is exactly the unit part
            # of a real code of that text, and the other part passed on as predicted.
            if feedback == "recompress":
                low = self._reshape_as_lower_compressed(pred.reshape(1, D))
                if getattr(lower, "ar_time_token", None) is not None:
                    passes = max(1, int(self._level_setting("AR_DECODE_PASSES", 1) or 1))
                    seq, real = lower.ar_decode_passes(low, passes)[-1]
                else:
                    seq, real = lower.compressed_to_denoised(low, t0, self_cond=None)
                nxt = self.norm_tokens(lower.compress(seq, real).reshape(1, 1, D))
            else:
                assert feedback == "raw", f"feedback {feedback!r}: expected 'recompress' or 'raw'"
                nxt = pred
            ctx = torch.cat([ctx, nxt[0]], dim=0)
            new.append(nxt[0])
        return torch.cat(new, dim=0) if new else ctx[:0]
