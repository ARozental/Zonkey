import contextlib
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, Literal, Callable
from configs.default_config import Config


_LAYER_CHECKPOINT_OFF = [0]   # > 0 inside zonkey_layer._frozen_parameters (see below)


def _checkpoint_layers():
    """GRADIENT_CHECKPOINT_SCOPE "stack_layers": each transformer layer of every stack is
    checkpointed inside the (compiled) stack, so the recompute is part of the compiled backward
    and never looks a graph up in dynamo's cache again (the pass-level checkpoint did, and with
    several batch sizes in flight it could pick a different graph: CheckpointError).
    Not inside a temporary parameter freeze: the recompute in backward would see the parameters
    trainable again (different requires_grad, CheckpointError in eager mode)."""
    return (bool(Config.USE_GRADIENT_CHECKPOINTING)
            and getattr(Config, "GRADIENT_CHECKPOINT_SCOPE", "all") == "stack_layers"
            and torch.is_grad_enabled() and _LAYER_CHECKPOINT_OFF[0] == 0)


def open_new_attention_gates(module: nn.Module, missing_keys, loaded_keys) -> int:
    """After a load with strict=False: an attention gate (GATED_ATTENTION) that the checkpoint
    did not have, in a layer whose attention weights it did have, starts open (weight 0, bias 6:
    a factor of 0.998 on every head) instead of at its random start (about 0.5). The layer then
    computes what its loaded weights computed without a gate. This is the case of a Decompressor
    trained as a decoder layer and continued as an encoder layer (Config.DECOMPRESSOR_ENCODER).
    Returns the number of gate tensors set."""
    loaded, live, done = set(loaded_keys), module.state_dict(), 0     # state_dict shares the parameters' storage
    with torch.no_grad():
        for key in missing_keys:
            stem, _, leaf = key.rpartition(".gate_proj.")
            if not stem or leaf not in ("weight", "bias") or stem + ".W_qkv.weight" not in loaded:
                continue
            if leaf == "weight":
                live[key].zero_()
            else:
                live[key].fill_(6.0)
            done += 1
    return done


def _stack_precision():
    """16-bit autocast inside the transformer stacks when Config.STACK_BF16 (or Config.STACK_DTYPE in
    {"bf16", "fp16"}). Linear and SDPA matmuls run on 16-bit Tensor Cores while operations sensitive
    to mantissa density near 0 or 1 (RoPE trig, existence bias/softmax, XSA unit-vector projection,
    sigmoid/SiLU gates, LayerNorm, residual stream, and stack outputs) stay float32."""
    dtype_name = str(getattr(Config, "STACK_DTYPE", "") or "").lower()
    if dtype_name == "fp16" and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.float16)
    if (dtype_name == "bf16" or getattr(Config, "STACK_BF16", False)) and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _xsa_project_out(attn_output: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exclusive Self-Attention (https://arxiv.org/abs/2603.09078) in float32: unit-vector
    normalization and self-value cancellation stay float32 so attention-sink subtraction (e.g.
    DECOMPRESSOR_QUERIES_APART) never suffers bf16/fp16 catastrophic cancellation."""
    ao = attn_output.float()
    vn = F.normalize(v.float(), dim=-1)
    return ao - (ao * vn).sum(dim=-1, keepdim=True) * vn

class RotaryPositionalEncoding(nn.Module):
    """Rotary Positional Encoding (RoPE) - Optimized version."""
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # Precompute cos and sin for max length
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer('cos_cached', freqs.cos())
        self.register_buffer('sin_cached', freqs.sin())
    
    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0) -> torch.Tensor:
        """
        Apply rotary embeddings to input tensor.
        
        Args:
            x: Input tensor of shape (batch_size, n_heads, seq_len, head_dim)
            seq_len: Sequence length
            offset: Position offset for incremental generation
            
        Returns:
            Tensor with rotary embeddings applied
        """
        batch_size, n_heads, seq_len, head_dim = x.shape
        
        # Get cached cos and sin values with offset for generation
        cos = self.cos_cached[offset:offset+seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim//2)
        sin = self.sin_cached[offset:offset+seq_len].unsqueeze(0).unsqueeze(0)
        
        # Reshape x to separate pairs of dimensions (matching original implementation); compute
        # rotation in float32 and cast back to x.dtype so Q, K, V share dtype entering SDPA.
        orig_dtype = x.dtype
        xf = x.float().reshape(batch_size, n_heads, seq_len, head_dim // 2, 2)
        x0, x1 = xf[..., 0], xf[..., 1]
        
        # Apply rotation formula
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        
        # Combine back
        out = torch.stack([out0, out1], dim=-1)
        return out.reshape(batch_size, n_heads, seq_len, head_dim).to(orig_dtype)

class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding from 'Attention is All You Need'.
    Applied to Q and K tensors (not embeddings directly)."""
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute position encodings
        position = torch.arange(max_seq_len).unsqueeze(1).float()  # (max_seq_len, 1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(base) / dim))  # (dim//2,)
        
        # Create position encodings: (max_seq_len, dim)
        pe = torch.zeros(max_seq_len, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0) -> torch.Tensor:
        """
        Apply sinusoidal positional encodings to input tensor.
        
        Args:
            x: Input tensor of shape (batch_size, n_heads, seq_len, head_dim)
            seq_len: Sequence length
            offset: Position offset for incremental generation
            
        Returns:
            Tensor with positional encodings added
        """
        batch_size, n_heads, seq_len, head_dim = x.shape
        
        # Get position encodings with offset
        # Shape: (seq_len, head_dim)
        pos_enc = self.pe[offset:offset+seq_len, :head_dim]
        
        # Reshape to match input dimensions: (1, 1, seq_len, head_dim)
        pos_enc = pos_enc.unsqueeze(0).unsqueeze(0)
        
        # Add positional encodings to input (preserve x.dtype under autocast)
        return (x.float() + pos_enc).to(x.dtype)

def _make_pos_encoding(d_head: int, max_seq_len: int) -> nn.Module:
    if str(getattr(Config, "POS", "sinusoidal")).lower() == "rope":
        return RotaryPositionalEncoding(d_head, max_seq_len)
    return SinusoidalPositionalEncoding(d_head, max_seq_len)

class DecoderAttention(nn.Module):
    """Multi-head attention with RoPE, optional soft existence masking, and KV cache support."""
    
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_k)
        
        # Linear projections - using single projection for efficiency
        self.W_qkv = nn.Linear(d_model, 3 * d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.pos = _make_pos_encoding(self.d_k, max_seq_len)
        self.q_pos = torch.arange(max_seq_len+5, device=Config.DEVICE) #+5 to time and compressed vectors, we can get it from config later
        self.k_pos = torch.arange(max_seq_len+5, device=Config.DEVICE)
        self.register_buffer('ones', torch.ones(1,1,device=Config.DEVICE))
        self.register_buffer('zeros', torch.zeros(1,1,device=Config.DEVICE))

        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        x: torch.Tensor, 
        kv_cache: Optional[Dict[str, torch.Tensor]] = None,
        return_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        batch_size, seq_len, _ = x.shape
        
        # Single projection for Q, K, V - more efficient
        qkv = self.W_qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, n_heads, seq_len, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]


        if kv_cache is not None:
            # We're in generation mode - x is just the new token(s)
            cache_len = kv_cache['k'].shape[2]
            Q = self.pos(Q, seq_len, offset=cache_len)
            K = self.pos(K, seq_len, offset=cache_len)

            # Concatenate with cached K, V
            K = torch.cat([kv_cache['k'], K], dim=2)
            V = torch.cat([kv_cache['v'], V], dim=2)

            # Update total sequence length for masking
            total_seq_len = K.shape[2]

            # Compute attention scores in float32; only mask the new query positions against future keys
            scores = torch.matmul(Q, K.transpose(-2, -1)).float() * self.scale
            causal = torch.triu(
                self.ones.float().expand(seq_len, total_seq_len) * float('-inf'),
                diagonal=cache_len + 1
            )
            scores = scores + causal.unsqueeze(0).unsqueeze(0)
            attn_weights = F.softmax(scores, dim=-1).to(V.dtype)
            attn_output = torch.matmul(attn_weights, V)
        else:
            # Normal forward pass: plain causal attention (dropout was never applied here), the
            # same math as an explicit -inf upper-triangle mask, in one fused kernel.
            Q = self.pos(Q, seq_len)
            K = self.pos(K, seq_len)
            attn_output = F.scaled_dot_product_attention(Q, K, V, is_causal=True, scale=self.scale)
        
        # === XSA: main trick from https://arxiv.org/abs/2603.09078 (Exclusive Self-Attention) ===
        v_self = V[:, :, -seq_len:, :] if kv_cache is not None else V
        attn_output = _xsa_project_out(attn_output, v_self).to(V.dtype)
        # =============================================================================

        # Transpose back and reshape
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        if return_cache:
            new_cache = {'k': K, 'v': V}
            return output, new_cache
        return output      

def expectation_attention_weights(scores: torch.Tensor, existence_probs: torch.Tensor,
                                  allowed: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Probabilistic attention, the "expectation" rule (Config.PROBABILISTIC_ATTENTION; the other
    rule, "bias", is the branch of ProbabilisticAttention.forward that adds log existence ratios
    to the scores).

    existence_probs [B, T] is the probability that each position is there: 1 on the prefix and on
    the unit, falling behind every boundary, so non-increasing along T. Read it as the survival
    function of the unit's last position E (P(E >= k) = existence[k]). Given that the query q is
    there, the keys up to E are there and the later ones are not, and the attention is the
    average over E of an ordinary softmax over the keys <= E:

        w[q, k] = exp(s[q, k]) * sum_{e >= max(k, q)} P(E = e | E >= q) / sum_{j <= e} exp(s[q, j])

    Every row of an existing query sums to one. A key behind the query gets at most
    existence[k] / existence[q] whatever its score, and so do all the keys from k on together:
    a boundary discounts what is read behind it by exactly its probability. Under the "bias"
    rule the discount is a term inside one softmax, and a head undoes it with a higher score.
    With existences of 0 and 1 the two rules are the same softmax over the existing keys.

    scores [B, H, T, T] (query, key). allowed [T, T] bool (query, key), optional: pairs that
    may attend at all (the decoding stacks' isolated prefix); every query must be allowed its
    own position. Returns float32 weights [B, H, T, T]; call it with autocast off.
    The cumulative sums are products with constant triangular matrices: plain matmuls, nothing
    for the compiler to unroll. Where float32 matmuls run in TF32 (CUDA with
    torch.set_float32_matmul_precision("high"), as scripts/train.py sets it) their inputs are
    rounded to 10 bits: every weight is then right to about 1e-3 of ITSELF, so rows sum to one
    within about 1e-3 and the bound on the keys behind the query holds to the same relative
    error (measured on a GPU: row sums off by 8e-4, against 5e-7 in IEEE float32). Scores enter as exp(score - the row's best score), and a score
    more than 30 below the row's best counts as 30 below: that bounds every intermediate of the
    backward pass in float32, and it changes a weight by more than 1e-13 only for a query whose
    keys up to some end ALL score 30 below a key behind that end (those keys then share that
    end's weight evenly instead of by their scores).
    """
    T = scores.shape[-1]
    p = existence_probs.float()
    ones = torch.ones(T, T, device=scores.device, dtype=torch.float32)
    upper = torch.triu(ones)                                       # [k, e] = 1 where k <= e
    lower = torch.tril(ones)                                       # [e, m] = 1 where e >= m
    following = torch.cat([p[:, 1:], p.new_zeros(p.shape[0], 1)], dim=1)
    end_mass = (p - following).clamp_min(0.0)                      # P(E = e), [B, T]
    # P(E = e | E >= q), [B, q, e]: the masses from q on over their sum. That sum is existence[q]
    # where the existence does not rise; taking the sum keeps every row a distribution anyway.
    # Summed elementwise, not as a matmul: exact float32 also where matmuls run in TF32.
    cond = end_mass[:, None, :] * upper
    cond = cond / cond.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    valid = (p > 0)[:, None, None, :]
    if allowed is not None:
        valid = valid & allowed[None, None]
    s = scores.float()
    top = s.masked_fill(~valid, float("-inf")).amax(dim=-1, keepdim=True).detach()
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    a = torch.exp((s - top).clamp(-30.0, 0.0)) * valid.to(s.dtype)
    partial = torch.matmul(a, upper).clamp_min(1e-30)              # S[q, e] = sum_{k <= e} a[q, k]
    tail = torch.matmul(cond[:, None] / partial, lower)            # C[q, m] = sum_{e >= m} cond[q, e] / S[q, e]
    own = torch.diagonal(tail, dim1=-2, dim2=-1).unsqueeze(-1)     # C[q, q], for the keys before q
    return a * torch.where(upper.bool(), tail, own)


class ProbabilisticAttention(nn.Module):    
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_k)
        
        # Linear projections - using single projection for efficiency
        self.W_qkv = nn.Linear(d_model, 3 * d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        # Rotary positional encoding
        self.pos = _make_pos_encoding(self.d_k, max_seq_len)
        self.q_pos = torch.arange(max_seq_len+5, device=Config.DEVICE) #+5 to time and compressed vectors, we can get it from config later
        self.k_pos = torch.arange(max_seq_len+5, device=Config.DEVICE)
        self.register_buffer('ones', torch.ones(1,1,device=Config.DEVICE))
        self.register_buffer('zeros', torch.zeros(1,1,device=Config.DEVICE))

        
        self.dropout = nn.Dropout(dropout)
        if Config.GATED_ATTENTION:
            self.gate_proj = nn.Linear(d_model, self.n_heads * self.d_k)
        else:
            self.gate_proj = None
        # How a soft existence enters the attention (Config.PROBABILISTIC_ATTENTION, set by
        # ZonkeyLayer on its Compressor, Decompressor and Denoiser): "bias" adds log existence
        # ratios to the scores inside the softmax; "expectation" averages the softmax over where
        # the unit ends (expectation_attention_weights). The causal read is the same under both.
        self.existence_rule = "bias"

    def forward(
        self,
        x: torch.Tensor,
        existence_probs: Optional[torch.Tensor] = None,
        causal: bool = False,
        isolated_prefix: int = 0,
        queries_apart: bool = False,
    ) -> Tuple[torch.Tensor]:
        """
        Apply multi-head attention with optional KV caching.
        Optimized version with asymmetric existence probability scaling using FlashAttention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            existence_probs: Optional existence probabilities             
            causal: strictly left to right (the AR pass, Config.AR_WEIGHT): a query sees itself
                and earlier keys only. existence_probs is then read as real / not real
                (positions at 0 are neither read nor written); the soft scaling of later keys
                has nothing to act on.
            isolated_prefix: the first isolated_prefix positions (the decode prompt: time,
                self-condition, code) are read by every position and read only each other, so
                nothing that follows can change them (the encoder Decompressor,
                Config.DECOMPRESSOR_ENCODER).
            queries_apart: with isolated_prefix, a position after the prefix reads the prefix and
                itself, not the other positions after it (Config.DECOMPRESSOR_QUERIES_APART). Under
                XSA (below, every layer) no position's output keeps the part along its own value,
                so what a query gets from "itself" is only a share of the weight: a sink that
                scales its read of the prefix (its own state goes on through the residual).
        Returns:
            output
        """
        batch_size, seq_len, _ = x.shape
        
        # Single projection for Q, K, V - more efficient
        qkv = self.W_qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, n_heads, seq_len, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]
        
        Q = self.pos(Q, seq_len)
        K = self.pos(K, seq_len)
                
        # Construct efficient mask in float32 for numerical accuracy, then match Q.dtype for SDPA
        attn_bias = None
        if causal:
            attn_bias = torch.full((seq_len, seq_len), float('-inf'), device=x.device, dtype=torch.float32).triu(1)
            attn_bias = attn_bias.unsqueeze(0).expand(batch_size, seq_len, seq_len)
            if existence_probs is not None:
                attn_bias = attn_bias.masked_fill(~(existence_probs > 0).unsqueeze(1), float('-inf'))
            attn_bias = attn_bias.unsqueeze(1)
        elif existence_probs is not None and self.existence_rule != "expectation":
            # exist_probs shape: (B, T)
            # Work in float32 log space for numerical stability
            log_exist = torch.log(existence_probs.float().clamp(min=1e-20))
            
            # Compute log(p[k]) - log(p[q])
            # Broadcast to (B, T, T)
            log_exist_k = log_exist.unsqueeze(1)  # (B, 1, T) keys
            log_exist_q = log_exist.unsqueeze(2)  # (B, T, 1) queries
            diff = log_exist_k - log_exist_q      # (B, T, T)
            
            # Apply asymmetric scaling: key at position k affects query at position q only if k > q
            # This corresponds to the upper triangle (diagonal=1)
            attn_bias = torch.triu(diff, diagonal=1)
            
            # Mask invalid keys (where existence_probs == 0) with -inf
            valid_mask = (existence_probs > 0)
            attn_bias = attn_bias.masked_fill(~valid_mask.unsqueeze(1), float('-inf'))
            
            # Expand for heads: (B, 1, T, T)
            attn_bias = attn_bias.unsqueeze(1)

        if isolated_prefix > 0:
            wall = torch.zeros(seq_len, seq_len, device=x.device, dtype=torch.float32)
            wall[:isolated_prefix, isolated_prefix:] = float('-inf')
            if queries_apart:
                wall[isolated_prefix:, isolated_prefix:] = float('-inf')
                wall.diagonal().zero_()
            attn_bias = wall if attn_bias is None else attn_bias + wall

        if self.existence_rule == "expectation" and existence_probs is not None and not causal:
            allowed = None
            if isolated_prefix > 0:
                allowed = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
                allowed[:isolated_prefix, isolated_prefix:] = False
                if queries_apart:
                    allowed[isolated_prefix:, isolated_prefix:] = False
                    allowed.fill_diagonal_(True)
            # Never in 16 bits, whatever precision the stack runs in (_stack_precision): the sums
            # over the keys and over the unit's end span many orders of magnitude.
            if Q.is_cuda and torch.is_autocast_enabled():
                with torch.autocast("cuda", enabled=False):
                    scores = torch.matmul(Q.float(), K.float().transpose(-2, -1)) * self.scale
                    weights = expectation_attention_weights(scores, existence_probs, allowed)
            else:
                scores = torch.matmul(Q.float(), K.float().transpose(-2, -1)) * self.scale
                weights = expectation_attention_weights(scores, existence_probs, allowed)
            if self.training and self.dropout.p > 0:
                weights = F.dropout(weights, p=self.dropout.p)
            attn_output = torch.matmul(weights.to(V.dtype), V)
        else:
            sdpa_mask = None if attn_bias is None else attn_bias.to(Q.dtype)

            # Apply Scaled Dot Product Attention (uses FlashAttention/MemoryEfficient kernels; softmax accumulates in fp32)
            attn_output = F.scaled_dot_product_attention(
                Q, K, V,
                attn_mask=sdpa_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                scale=self.scale
            )

        # === XSA in float32: avoids 16-bit cancellation on attention sinks ===
        attn_output = _xsa_project_out(attn_output, V)
        # =====================================================================

        # Zero out attention output for invalid queries (rows)
        if existence_probs is not None:
            q_valid = (existence_probs > 0).view(batch_size, 1, seq_len, 1)
            attn_output = attn_output * q_valid

        if Config.GATED_ATTENTION: 
            Y_heads = attn_output  # float32 [B, nhead, T, d_k]

            # G1 Gating: compute sigmoid in float32 so gates near 0 or 1 never saturate to exact 1.0/0.0 in bf16
            gate_input = self.gate_proj(x).float()
            gate_input = gate_input.view(batch_size, seq_len, self.n_heads, self.d_k)  
            gate = torch.sigmoid(gate_input).transpose(1, 2)
            Y_gated = Y_heads * gate

            # Concatenate heads and output projection
            attn_output = Y_gated.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        else: 
            # Transpose back and reshape
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.view(batch_size, -1, self.d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        return output      

    def cross_forward(
        self,
        seq1: torch.Tensor,
        seq2: torch.Tensor,
        seq1_exist_probs: Optional[torch.Tensor] = None,
        seq2_exist_probs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply multi-head cross-attention with existence probabilities.
        seq2 provides queries, seq1 provides keys and values.
        
        Args:
            seq1: Input tensor of shape (batch_size, seq_len1, d_model)
            seq2: Input tensor of shape (batch_size, seq_len2, d_model)
            seq1_exist_probs: Existence probabilities for seq1 (batch_size, seq_len1)
            seq2_exist_probs: Existence probabilities for seq2 (batch_size, seq_len2)
        Returns:
            output: Tensor of shape (batch_size, seq_len2, d_model)
        """
        batch_size, seq_len1, _ = seq1.shape
        _, seq_len2, _ = seq2.shape
        
        # Compute Q, K, V using single projection
        qkv_seq1 = self.W_qkv(seq1)  # (batch_size, seq_len1, 3 * d_model)
        qkv_seq2 = self.W_qkv(seq2)  # (batch_size, seq_len2, 3 * d_model)
        
        # Reshape and split for seq1 (K, V)
        qkv_seq1 = qkv_seq1.reshape(batch_size, seq_len1, 3, self.n_heads, self.d_k)
        qkv_seq1 = qkv_seq1.permute(2, 0, 3, 1, 4)  # (3, batch_size, n_heads, seq_len1, d_k)
        _, K, V = qkv_seq1[0], qkv_seq1[1], qkv_seq1[2]  # Ignore Q from seq1
        
        # Reshape and split for seq2 (Q)
        qkv_seq2 = qkv_seq2.reshape(batch_size, seq_len2, 3, self.n_heads, self.d_k)
        qkv_seq2 = qkv_seq2.permute(2, 0, 3, 1, 4)  # (3, batch_size, n_heads, seq_len2, d_k)
        Q = qkv_seq2[0]  # (batch_size, n_heads, seq_len2, d_k)
        
        # Apply rotary positional encoding
        Q = self.pos(Q, seq_len2)
        K = self.pos(K, seq_len1)
        
        # Compute attention scores and softmax in float32 for precision near 0 and 1
        scores = torch.matmul(Q, K.transpose(-2, -1)).float() * self.scale  # (batch_size, n_heads, seq_len2, seq_len1)
        
        # Apply existence probability masking
        if seq1_exist_probs is not None and seq2_exist_probs is not None:
            seq2_exist = seq2_exist_probs.float().view(batch_size, 1, seq_len2, 1)
            seq1_exist = seq1_exist_probs.float().view(batch_size, 1, 1, seq_len1)
            
            # Create validity mask for hard masking zeros
            valid_q = seq2_exist > 0  # (batch_size, 1, seq_len2, 1)
            valid_k = seq1_exist > 0  # (batch_size, 1, 1, seq_len1)
            
            mask = torch.zeros_like(scores)
            neg_inf = torch.finfo(scores.dtype).min
            
            # Hard mask: positions with existence=0 can't attend or be attended to
            mask = mask.masked_fill(~valid_q, neg_inf)  # Mask invalid queries
            mask = mask.masked_fill(~valid_k, neg_inf)  # Mask invalid keys
            
            # Asymmetric scaling: key at position k affects query at position q
            # If k > q: multiply by P(k exists | q exists) = seq1_exist_probs[k] / seq2_exist_probs[q]
            log_seq2_exist = torch.log(seq2_exist_probs.float().clamp(min=1e-20))
            log_seq1_exist = torch.log(seq1_exist_probs.float().clamp(min=1e-20))
            
            # Create scaling matrix
            log_seq1_keys = log_seq1_exist.unsqueeze(1).expand(-1, seq_len2, -1)
            log_seq2_queries = log_seq2_exist.unsqueeze(2).expand(-1, -1, seq_len1)
            
            scale_matrix = log_seq1_keys - log_seq2_queries
            
            # Apply scaling only when key position > query position
            key_after_query = (self.k_pos[:seq_len1].view(1, -1) > self.q_pos[:seq_len2].view(-1, 1))
            scale_matrix = torch.where(
                key_after_query.unsqueeze(0),
                scale_matrix,
                torch.zeros_like(scale_matrix)
            )
            mask = mask + scale_matrix.unsqueeze(1)  # Add head dimension
            
            scores = scores + mask
        
        # Apply softmax in float32, then cast to V.dtype for matmul
        attn_weights = F.softmax(scores, dim=-1)
        
        # Handle numerical issues
        if seq2_exist_probs is not None:
            q_invalid = ~(seq2_exist_probs > 0).view(batch_size, 1, seq_len2, 1)
            attn_weights = attn_weights.masked_fill(q_invalid, 0.0)
        attn_weights = torch.nan_to_num(attn_weights, 0.0)
        attn_weights = self.dropout(attn_weights).to(V.dtype)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)  # (batch_size, n_heads, seq_len2, d_k)
        
        # Transpose back and reshape
        attn_output = attn_output.transpose(1, 2).contiguous()  # (batch_size, seq_len2, n_heads, d_k)
        attn_output = attn_output.view(batch_size, seq_len2, self.d_model)  # (batch_size, seq_len2, d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)  # (batch_size, seq_len2, d_model)
        
        return output

class EfficientLocalAttention(nn.Module):
    """Optimized local attention using unfold for sliding windows: lower memory, faster for long seq."""
    def __init__(self, d_model: int, n_heads: int = 8, window_size: int = 100, 
                 max_seq_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.half_window = window_size // 2
        self.effective_window_size = 2 * self.half_window + 1  # Matches original (e.g., 101 for window_size=100)
        self.scale = 1.0 / math.sqrt(self.d_head)
        
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.pos = _make_pos_encoding(self.d_head, max_seq_len)

        if Config.GATED_ATTENTION:
            self.gate_proj = nn.Linear(d_model, self.n_heads * self.d_head)
        else:
            self.gate_proj = None

    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        # Project QKV
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape: [B, L, H, D] -> [B, H, L, D]
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # Pad K and V (before applying RoPE)
        pad_left = self.half_window
        pad_right = self.half_window
        k_padded = F.pad(k, (0, 0, pad_left, pad_right), mode='constant', value=0)
        v_padded = F.pad(v, (0, 0, pad_left, pad_right), mode='constant', value=0)
        
        # Unfold: B H L D W
        k_unfolded = k_padded.unfold(dimension=2, size=self.effective_window_size, step=1)
        v_unfolded = v_padded.unfold(dimension=2, size=self.effective_window_size, step=1)
        
        # Apply window-relative positional encoding
        # Q uses center position of window (half_window), K uses positions [0, 1, ..., window_size-1]
        # This makes positions relative within the window, not absolute in the document
        
        if isinstance(self.pos, RotaryPositionalEncoding):
            # RoPE: use cached cos/sin for center position
            cos_q = self.pos.cos_cached[self.half_window:self.half_window+1].unsqueeze(0).unsqueeze(0)  # (1, 1, 1, dim//2)
            sin_q = self.pos.sin_cached[self.half_window:self.half_window+1].unsqueeze(0).unsqueeze(0)
            
            # Apply RoPE to Q using center position
            q_reshaped = q.reshape(batch_size, self.n_heads, seq_len, self.d_head // 2, 2)
            q0, q1 = q_reshaped[..., 0], q_reshaped[..., 1]
            q_out0 = q0 * cos_q - q1 * sin_q
            q_out1 = q0 * sin_q + q1 * cos_q
            q = torch.stack([q_out0, q_out1], dim=-1).reshape(batch_size, self.n_heads, seq_len, self.d_head)
            
            # Apply RoPE to unfolded K with window-relative positions [0, 1, ..., window_size-1]
            k_unfolded = k_unfolded.transpose(-1, -2)  # [B, H, L, D, W] -> [B, H, L, W, D]
            BHL = batch_size * self.n_heads * seq_len
            k_for_rope = k_unfolded.reshape(BHL, self.effective_window_size, self.d_head).unsqueeze(1)  # [B*H*L, 1, W, D]
            k_with_rope = self.pos(k_for_rope, self.effective_window_size, offset=0)  # [B*H*L, 1, W, D]
            k_unfolded = k_with_rope.squeeze(1).reshape(batch_size, self.n_heads, seq_len, self.effective_window_size, self.d_head)
            k_unfolded = k_unfolded.transpose(-1, -2)  # [B, H, L, W, D] -> [B, H, L, D, W]
        else:
            # Sinusoidal: apply relative positional encoding
            # Q gets center position encoding, K gets window-relative positions
            # Apply to Q: use center position (half_window) for all queries
            q_for_pos = q.unsqueeze(2)  # [B, H, L, 1, D] - treat each query as seq_len=1
            q = self.pos(q_for_pos.reshape(batch_size * self.n_heads * seq_len, 1, 1, self.d_head), 
                         seq_len=1, offset=self.half_window)
            q = q.reshape(batch_size, self.n_heads, seq_len, self.d_head)
            
            # Apply to K: use window-relative positions [0, 1, ..., window_size-1]
            k_unfolded = k_unfolded.transpose(-1, -2)  # [B, H, L, D, W] -> [B, H, L, W, D]
            BHL = batch_size * self.n_heads * seq_len
            k_for_pos = k_unfolded.reshape(BHL, 1, self.effective_window_size, self.d_head)  # [B*H*L, 1, W, D]
            k_with_pos = self.pos(k_for_pos, self.effective_window_size, offset=0)  # [B*H*L, 1, W, D]
            k_unfolded = k_with_pos.squeeze(1).reshape(batch_size, self.n_heads, seq_len, self.effective_window_size, self.d_head)
            k_unfolded = k_unfolded.transpose(-1, -2)  # [B, H, L, W, D] -> [B, H, L, D, W]
        
        # Scores and softmax in float32 for precision near 0 and 1
        scores = (torch.einsum('bhqd,bhqdw->bhqw', q, k_unfolded)).float() * self.scale
        
        # Clamp scores for stability
        scores = torch.clamp(scores, min=-60.0, max=60.0)
        
        # Mask handling
        if mask is not None:
            mask = mask.bool() if mask.dtype != torch.bool else mask
            mask_padded = F.pad(mask, (pad_left, pad_right), mode='constant', value=False)
            mask_unfolded = mask_padded.unfold(dimension=1, size=self.effective_window_size, step=1)  # B L W
            mask_unfolded = mask_unfolded.unsqueeze(1)  # B 1 L W
            local_attn_mask = torch.full_like(scores, float('-inf'))
            local_attn_mask = local_attn_mask.masked_fill(mask_unfolded, 0.0)
            scores = scores + local_attn_mask
        
        # Improved softmax handling in float32 to avoid NaNs and preserve tail precision
        max_scores = scores.max(dim=-1, keepdim=True)[0]
        all_masked = (max_scores == float('-inf'))
        attn_weights = torch.zeros_like(scores)
        non_masked = ~all_masked.squeeze(-1)
        if non_masked.any():
            attn_weights[non_masked] = F.softmax(scores[non_masked], dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.dropout(attn_weights).to(v_unfolded.dtype)
        
        # Output
        attn_output = torch.einsum('bhqw,bhqdw->bhqd', attn_weights, v_unfolded)
        
        # === XSA in float32 ===
        attn_output = _xsa_project_out(attn_output, v)
        # ======================

        if Config.GATED_ATTENTION:
            Y_heads = attn_output  # float32 [B, nhead, T, d_head]

            gate_input = self.gate_proj(x).float()
            gate_input = gate_input.view(batch_size, seq_len, self.n_heads, self.d_head)
            gate = torch.sigmoid(gate_input).transpose(1, 2)
            Y_gated = Y_heads * gate

            attn_output = Y_gated.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        else:
            # Reshape
            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        output = self.out_proj(attn_output)
        
        # Apply mask to output (matches original)
        if mask is not None:
            output = output * mask.unsqueeze(-1).to(dtype=output.dtype)
        
        return output
        

def ff_ratio(level: Optional[int] = None) -> float:
    """Config.FF_DIM_RATIO of a level: one number for all levels, or a list with one entry per level."""
    r = Config.FF_DIM_RATIO
    if isinstance(r, (list, tuple)):
        r = r[min(level or 0, len(r) - 1)]
    return float(r)


class SwiGLU(nn.Module):
    """Gated feed-forward block: W_out(silu(W_a x) * W_b x). `hidden` is the width of the gate."""
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w_in = nn.Linear(d_model, 2 * hidden)       # W_a and W_b in one projection
        self.w_out = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w_in(x).chunk(2, dim=-1)
        # Keep SiLU gating (a * sigmoid(a) * b) in float32 so values near 0 and 1 keep full precision
        gated = F.silu(a.float()) * b.float()
        return self.drop(self.w_out(self.drop(gated)))


def make_feed_forward(d_model: int, d_ff: int, dropout: float = 0.0) -> nn.Module:
    """The feed-forward block of a layer for Config.FF_ACTIVATION. d_ff is the GELU block's hidden
    size (ratio * d); the SwiGLU block takes 2/3 of it, which gives the same number of weights."""
    kind = str(getattr(Config, "FF_ACTIVATION", "gelu")).lower()
    if kind == "swiglu":
        hidden = max(8, int(round(2 * d_ff / 3 / 8)) * 8)
        return SwiGLU(d_model, hidden, dropout)
    assert kind == "gelu", f"FF_ACTIVATION {kind!r}: expected 'gelu' or 'swiglu'"
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout)
    )


class TransformerLayer(nn.Module):
    """Unified Transformer layer with conditional attention based on is_linear flag."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0, 
                 max_seq_len: int = 2048, window_size: int = None, decoder: bool = False,
                 compute_eos_fn: Optional[Callable] = None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.compute_eos_fn = compute_eos_fn
        
        # Conditionally instantiate only one attention module based on is_linear
        if decoder:
            self.self_attn = DecoderAttention(d_model, n_heads, max_seq_len, dropout)
        elif window_size is not None:
            self.self_attn = EfficientLocalAttention(
                d_model=d_model, n_heads=n_heads, window_size=window_size, 
                max_seq_len=max_seq_len, dropout=dropout
            )
        else:
            self.self_attn = ProbabilisticAttention(d_model, n_heads, max_seq_len, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feedforward (Config.FF_ACTIVATION: the GELU block, or SwiGLU with the same weight count)
        self.ff = make_feed_forward(d_model, int(d_ff), dropout)
    
    def encode(self, x: torch.Tensor, existence_probs: torch.Tensor, is_linear: bool = False,
               causal: bool = False, isolated_prefix: int = 0,
               queries_apart: bool = False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Encoder forward pass, with optional EoS computation. causal: the same layer read
        strictly left to right (ProbabilisticAttention only). isolated_prefix: see
        ProbabilisticAttention.forward."""
        residual = x
        x = self.norm1(x)
        
        if is_linear:
            assert not causal, "causal is not implemented for the linear attention"
            assert not isolated_prefix, "isolated_prefix is not implemented for the linear attention"
            mask = existence_probs.bool() if is_linear else None
            attn_out = self.self_attn(x, mask=mask)
        elif isolated_prefix:
            attn_out = self.self_attn(x, existence_probs=existence_probs, causal=causal,
                                      isolated_prefix=isolated_prefix, queries_apart=queries_apart)
        elif causal:
            attn_out = self.self_attn(x, existence_probs=existence_probs, causal=True)
        else:
            attn_out = self.self_attn(x, existence_probs=existence_probs)


        # Use self_attn with mask from existence_probs (boolean for linear mode)
        
        # EoS computation if enabled (only for non-linear mode)
        if not is_linear and self.compute_eos_fn is not None:
            existence_probs, attn_out = self.compute_eos_fn(attn_out)
        
        x = residual.float() + attn_out.float()
        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = residual + x.float()
        return existence_probs, x

    def cross_encode(
        self,
        seq1: torch.Tensor,
        seq2: torch.Tensor,
        seq1_exist_probs: torch.Tensor = None,
        seq2_exist_probs: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Apply cross-attention encoding where seq1 provides queries and seq2 provides keys/values.
        Mirrors the TransformerLayer forward pass but uses cross-attention and the full feedforward model.
        
        Args:
            seq1: Input tensor of shape (batch_size, seq_len1, d_model)
            seq2: Input tensor of shape (batch_size, seq_len2, d_model)
            seq1_exist_probs: Existence probabilities for seq1 (batch_size, seq_len1)
            seq2_exist_probs: Existence probabilities for seq2 (batch_size, seq_len2)
        Returns:
            output: Tensor of shape (batch_size, seq_len1, d_model)
        """
        # Cross-attention: seq1 queries attend to seq2 keys/values
        attn_output = self.self_attn.cross_forward(seq2, seq1, seq2_exist_probs, seq1_exist_probs)
        
        # Residual connection and layer normalization (keep residual stream float32)
        output = self.norm1(seq1.float() + attn_output.float())
        
        # Feedforward with full sequential model (including GELU)
        ff_output = self.ff(output)
        
        # Second residual connection and layer normalization
        output = self.norm2(output + ff_output.float())
        
        return output
    
    def decode(
        self, 
        x: torch.Tensor,
        kv_cache: Optional[Dict[str, torch.Tensor]] = None,
        return_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Decoder mode: uses causal mask, supports KV caching."""
        # Self attention with causal masking
        residual = x
        x = self.norm1(x)
        
        if return_cache:
            x, new_cache = self.self_attn(
                x, 
                kv_cache=kv_cache, return_cache=True
            )
        else:
            x = self.self_attn(x)
            new_cache = None
            
        x = residual.float() + x.float()
        
        # Feedforward
        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = residual + x.float()
        
        if return_cache:
            return x, new_cache
        return x, None


class Transformer(nn.Module):
    """Unified Transformer with conditional layer instantiation."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int = 2048, 
                 dropout: float = 0.0, num_layers: int = 6, window_size: int = None,
                 compute_eos_fn: Optional[Callable] = None, decoder: bool = False,
                 use_rezero: bool = False, init_scale: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        # Conditionally create layers with the same is_linear flag (no dual modes per model)
        self.layers = nn.ModuleList([
            TransformerLayer(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout,
                max_seq_len=max_seq_len, window_size=window_size,
                compute_eos_fn=compute_eos_fn, decoder=decoder
            ) for _ in range(num_layers)
        ])
        
        self.last_layer_norm = nn.LayerNorm(d_model)
        
        # ReZero scales if enabled
        if use_rezero:
            self.residual_scales = nn.Parameter(torch.ones(num_layers) * init_scale)
        else:
            self.residual_scales = None
    
    def initialize_weights(self, layer_scale: float = 1.0):
        """Initialize weights for stable training."""
        for layer in self.layers:
            attn = layer.self_attn
            nn.init.normal_(attn.qkv_proj.weight, mean=0, std=layer_scale * 0.1)
            nn.init.zeros_(attn.qkv_proj.bias)
            nn.init.normal_(attn.out_proj.weight, mean=0, std=layer_scale * 0.01)
            nn.init.zeros_(attn.out_proj.bias)
            
            # FFN init
            nn.init.normal_(layer.ff[0].weight, mean=0, std=layer_scale * 0.5)
            nn.init.zeros_(layer.ff[0].bias)
            nn.init.normal_(layer.ff[3].weight, mean=0, std=layer_scale * 0.01)
            nn.init.zeros_(layer.ff[3].bias)
    
    def _layer_step(self, layer, x, existence_probs, is_linear, causal, isolated_prefix, existence_fn, existence_args,
                    queries_apart=False):
        """One layer and, with existence_fn, the existence the next layer attends with, read from
        this layer's output. One unit for the per-layer checkpoint, so what the read keeps for
        backward is recomputed like the layer's own activations."""
        existence_probs, x = layer.encode(x, existence_probs, is_linear=is_linear, causal=causal,
                                          isolated_prefix=isolated_prefix, queries_apart=queries_apart)
        if existence_fn is not None:
            real = existence_fn(x, *existence_args)             # [B, L]: the positions after the prompt
            prompt = existence_probs[:, :existence_probs.shape[1] - real.shape[1]]
            existence_probs = torch.cat([prompt, real.to(existence_probs.dtype)], dim=1)
        return existence_probs, x

    def encode(self, x: torch.Tensor, existence_probs: torch.Tensor, is_linear: bool = False, noise_level: Optional[torch.Tensor] = None,
               causal: bool = False, isolated_prefix: int = 0,
               existence_fn: Optional[Callable] = None, existence_args: tuple = (), queries_apart: bool = False,
               checkpoint_layers: bool = True):
        """
        Encode method - matches TransformerEncoder behavior exactly.
        
        Args:
            x: Input tensor
            existence_probs: Either float probabilities (normal mode) or boolean mask (linear mode)
            is_linear: If True, uses linear attention and treats existence_probs as boolean mask
            causal: the same weights read strictly left to right (the AR pass)
            isolated_prefix: see ProbabilisticAttention.forward (the encoder Decompressor)
            existence_fn: Config.EXISTENCE_PER_LAYER (the decode pass only). After every layer
                but the last, existence_fn(layer output, *existence_args) -> [B, L] replaces the
                existence of the L positions after the prompt, and the next layer attends with it.
                The return value is then (output, [the existence after each layer but the last,
                prompt positions included]).
        """
        layer_existence = None
        with _stack_precision():
            if noise_level is None and existence_fn is None and not isolated_prefix:
                ckpt = checkpoint_layers and _checkpoint_layers()
                for i, layer in enumerate(self.layers):
                    if ckpt:
                        existence_probs, x = torch.utils.checkpoint.checkpoint(
                            layer.encode, x, existence_probs, is_linear, causal, use_reentrant=False)
                    else:
                        existence_probs, x = layer.encode(x, existence_probs, is_linear=is_linear, causal=causal)
            elif noise_level is None:
                ckpt = checkpoint_layers and _checkpoint_layers()
                layer_existence = []
                last = len(self.layers) - 1
                for i, layer in enumerate(self.layers):
                    read = existence_fn if i < last else None
                    if ckpt:
                        existence_probs, x = torch.utils.checkpoint.checkpoint(
                            self._layer_step, layer, x, existence_probs, is_linear, causal, isolated_prefix,
                            read, existence_args, queries_apart, use_reentrant=False)
                    else:
                        existence_probs, x = self._layer_step(layer, x, existence_probs, is_linear, causal,
                                                              isolated_prefix, read, existence_args, queries_apart)
                    if read is not None:
                        layer_existence.append(existence_probs)
            else:
                assert not causal, "causal is not implemented together with noise_level"
                assert existence_fn is None and not isolated_prefix, "not implemented together with noise_level"
                i=0
                while i < len(self.layers)-1:
                    existence_probs, layer_out_clean = self.layers[i].encode(x, existence_probs, is_linear=is_linear)
                    existence_probs, layer_out_noisy = self.layers[i+1].encode(x, existence_probs, is_linear=is_linear)

                    noise_level = noise_level.view(-1,1,1)
                    x = layer_out_clean*(1-noise_level) + layer_out_noisy*noise_level
                    i += 2
            x = self.last_layer_norm(x)
        if existence_fn is not None:
            return x.float(), layer_existence
        return x.float()
    
    def forward(self, x: torch.Tensor, existence_probs: torch.Tensor, is_linear: bool = False, noise_level: Optional[torch.Tensor] = None,
                causal: bool = False, isolated_prefix: int = 0,
                existence_fn: Optional[Callable] = None, existence_args: tuple = (), queries_apart: bool = False):
        """Forward method - matches Transformer behavior exactly."""
        return self.encode(x, existence_probs, is_linear=is_linear, noise_level=noise_level, causal=causal,
                           isolated_prefix=isolated_prefix, existence_fn=existence_fn, existence_args=existence_args,
                           queries_apart=queries_apart)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Decode method - matches TransformerDecoder behavior exactly."""
        with _stack_precision():
            ckpt = _checkpoint_layers()
            for i, layer in enumerate(self.layers):
                if ckpt:
                    x, _ = torch.utils.checkpoint.checkpoint(layer.decode, x, use_reentrant=False)
                else:
                    x, _ = layer.decode(x)  # Ignore cache for full decode
            x = self.last_layer_norm(x)
        return x.float()
    
    def generate(self, prompt: torch.Tensor, n: int):
        """
        Generate vectors with optional KV caching for efficiency.
        Matches TransformerDecoder.generate behavior exactly.
        
        Args:
            prompt: Initial vectors (batch_size, prompt_len, d_model)
            n: Number of vectors to generate
            use_cache: Whether to use KV caching (much faster but uses more memory)
        """        
        # Efficient generation with KV caching
        generated = prompt
        kv_caches = [None] * self.num_layers
        
        # First pass: process the prompt and initialize caches
        x = prompt
        for i, layer in enumerate(self.layers):
            residual = x
            x, kv_caches[i] = layer.decode(x, kv_cache=None, return_cache=True)
            
            # Apply ReZero scaling if enabled
            # if self.residual_scales is not None:
            #     x = residual + self.residual_scales[i] * (x - residual)
        
        generated = x
        count = 0
        
        while count < n:
            # Only process the last vector
            next_input = generated[:, -1:, :]
            
            # Pass through layers with cached KV
            for i, layer in enumerate(self.layers):
                residual = next_input
                next_input, kv_caches[i] = layer.decode(
                    next_input, kv_cache=kv_caches[i], return_cache=True
                )
                
                # Apply ReZero scaling if enabled
                # if self.residual_scales is not None:
                #     next_input = residual + self.residual_scales[i] * (next_input - residual)
            
            generated = torch.cat([generated, next_input], dim=1)
            count += 1
        
        return generated

class AutoregressiveDecoder:
    """Uses ONLY the denoiser layers in strict causal mode for the auxiliary AR loss.
    Supports decompressor=None so we only train the denoiser autoregressively."""
    
    def __init__(self, decompressor, denoiser):
        if decompressor is None:
            self.all_layers = list(denoiser.layers)
        else:
            self.all_layers = list(decompressor.layers) + list(denoiser.layers)
        self.last_norm = denoiser.last_layer_norm
        self.num_layers = len(self.all_layers)
    
    def __call__(self, x):
        return self.forward_full(x)
    
    def forward_full(self, x):
        """Teacher-forced causal forward using only the selected layers."""
        with _stack_precision():
            for layer in self.all_layers:
                residual = x.float()
                normed = layer.norm1(residual)
                attn = layer.self_attn
                B, L, D = normed.shape

                qkv = attn.W_qkv(normed)
                qkv = qkv.reshape(B, L, 3, attn.n_heads, attn.d_k).permute(2, 0, 3, 1, 4)
                Q, K, V = qkv[0], qkv[1], qkv[2]
                Q = attn.pos(Q, L)
                K = attn.pos(K, L)

                attn_out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
                attn_out = _xsa_project_out(attn_out, V)

                if hasattr(attn, 'gate_proj') and attn.gate_proj is not None:
                    gate = torch.sigmoid(
                        attn.gate_proj(normed).float().view(B, L, attn.n_heads, attn.d_k).transpose(1, 2)
                    )
                    attn_out = attn_out * gate

                attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
                x = residual + attn.W_o(attn_out).float()

                residual = x
                x = layer.norm2(x)
                x = layer.ff(x)
                x = residual + x.float()

            return self.last_norm(x).float()

# Backward compatibility classes that use the unified Transformer
class TransformerEncoder(Transformer):
    """Backward compatible TransformerEncoder using unified Transformer."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int = 2048, 
                 dropout: float = 0.0, num_layers: int = 6, window_size: int = None,
                 compute_eos_fn: Optional[Callable] = None, 
                 use_rezero: bool = False, init_scale: float = 1.0):
        super().__init__(d_model, n_heads, d_ff, max_seq_len, dropout, num_layers, 
                        window_size, compute_eos_fn, use_rezero=use_rezero, init_scale=init_scale)
    
    def forward(self, x: torch.Tensor, existence_probs: torch.Tensor, is_linear: bool = False, noise_level: Optional[torch.Tensor] = None,
                causal: bool = False, isolated_prefix: int = 0,
                existence_fn: Optional[Callable] = None, existence_args: tuple = (), queries_apart: bool = False,
                checkpoint_layers: bool = True):
        return self.encode(x, existence_probs,is_linear=is_linear,noise_level=noise_level, causal=causal,
                           isolated_prefix=isolated_prefix, existence_fn=existence_fn, existence_args=existence_args,
                           queries_apart=queries_apart, checkpoint_layers=checkpoint_layers)

class TransformerDecoder(Transformer):
    """Backward compatible TransformerDecoder using unified Transformer."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int = 2048, 
                 dropout: float = 0.0, num_layers: int = 6, window_size: int = None,
                 compute_eos_fn: Optional[Callable] = None, decoder: bool = True,
                 use_rezero: bool = False, init_scale: float = 1.0):
        super().__init__(d_model, n_heads, d_ff, max_seq_len, dropout, num_layers, 
                        window_size, compute_eos_fn, decoder=decoder, use_rezero=use_rezero, init_scale=init_scale)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(x)

# Keep the original separate layer classes for backward compatibility if needed
class TransformerEncoderLayer(TransformerLayer):
    """Backward compatible encoder layer."""
    def forward(self, x: torch.Tensor, existence_probs: torch.Tensor, is_linear: bool = False) -> torch.Tensor:
        existence_probs, output = self.encode(x, existence_probs, is_linear)
        return output

class TransformerDecoderLayer(TransformerLayer):
    """Backward compatible decoder layer."""
    def forward(
        self, 
        x: torch.Tensor,
        kv_cache: Optional[Dict[str, torch.Tensor]] = None,
        return_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        return self.decode(x, kv_cache, return_cache)
