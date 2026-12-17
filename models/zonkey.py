import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import sys
import os
import io
import math
import contextlib
from torch.utils.checkpoint import checkpoint
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.default_config import Config
from models.zonkey_layer import ZonkeyLayer
from utils.content_id import prefix_hash_tensor, pow_table
from muon import SingleDeviceMuonWithAuxAdam, MuonWithAuxAdam, FastSingleDeviceMuonWithAuxAdam
import torch.distributed as dist

# Detached / logging-only keys. Including them in the mean rescales real losses
# without training anything (avg_bos_prob is .detach()'d).
METRIC_LOSS_KEYS = frozenset({"avg_bos_prob"})

# Terms added on top of a level's mean (the autoregressive losses, Config.AR_WEIGHT, the
# existence loss of the estimates read between the Denoiser's layers, Config.EXISTENCE_PER_LAYER,
# regularizers, "reg_", e.g. Config.BOS_LOGIT_BAND, and the auxiliary decoder rows,
# Config.AUX_DECODE_SHARE): they are divided by the number of the
# level's other terms, the coefficient a term inside the mean has, but do not enter the mean's
# count, and they are left out of loss/progress. So every other term keeps exactly the weight it
# has without them, and loss/progress of a run with them is the same sum as in a run without.
EXTRA_LOSS_PREFIXES = ("ar_", "layer_", "reg_", "dirty_interface_", "aux_decode_")

ENCODE_PARAM_FRAGMENTS = (
    ".compressor.",
    ".compressor_cls_emd",
    ".local_feature_extractor.",
    ".segment_splitter.",
)


def _eager_stacks():
    """Inside this block compiled modules run uncompiled. For generation loops that feed the
    stacks a new sequence length at every step: each length would be compiled on its own and
    count against the recompile limit the training graphs share."""
    stance = getattr(torch.compiler, "set_stance", None)
    return stance("force_eager") if stance is not None else contextlib.nullcontext()


def _as_loss_tensor(value):
    if isinstance(value, torch.Tensor):
        t = value
    elif hasattr(value, "tensor"):
        t = value.tensor
    else:
        return None
    return t if t.ndim == 0 else t.mean()


def aggregate_leveled_losses(leveled_losses):
    """Mean of non-metric losses per level, then LEVEL_LOSS_WEIGHT[l]. Scale of the
    per-level mean is preserved (not a sum) so the effective LR does not jump."""
    total = None
    level_totals = []
    weights = getattr(Config, "LEVEL_LOSS_WEIGHT", None)
    for l, losses in enumerate(leveled_losses):
        vals, extra = [], []
        for name, value in losses.items():
            if name in METRIC_LOSS_KEYS or name.startswith("metric_"):
                continue
            t = _as_loss_tensor(value)
            if t is not None:
                (extra if name.startswith(EXTRA_LOSS_PREFIXES) else vals).append(t)
        if not vals:
            level_totals.append(None)
            continue
        lvl = torch.stack(vals).mean()
        if extra:
            lvl = lvl + torch.stack(extra).sum() / len(vals)
        if weights is not None and l < len(weights):
            lvl = lvl * weights[l]
        level_totals.append(lvl)
        total = lvl if total is None else total + lvl
    if total is None:
        raise RuntimeError("aggregate_leveled_losses: no loss tensors")
    return total, level_totals


@torch.no_grad()
def aggregate_progress(leveled_losses):
    """loss/progress: aggregated exactly like aggregate_leveled_losses (same terms, same
    per-level mean and LEVEL_LOSS_WEIGHT), except that each term with a "metric_progress_<term>"
    entry uses that value instead. Those are the terms that grow harder or heavier as the model
    improves (gated and extra-negative reconstructions, p/right_pick-weighted interface), scored
    on a fixed task, so this number going down means the model is still learning."""
    total = None
    level_totals = []
    weights = getattr(Config, "LEVEL_LOSS_WEIGHT", None)
    for l, losses in enumerate(leveled_losses):
        vals = []
        for name, value in losses.items():
            if name in METRIC_LOSS_KEYS or name.startswith("metric_") or name.startswith(EXTRA_LOSS_PREFIXES):
                continue
            t = _as_loss_tensor(losses.get("metric_progress_" + name, value))
            if t is not None:
                vals.append(t.detach())
        if not vals:
            level_totals.append(None)
            continue
        lvl = torch.stack(vals).mean()
        if weights is not None and l < len(weights):
            lvl = lvl * weights[l]
        level_totals.append(lvl)
        total = lvl if total is None else total + lvl
    return total, level_totals

class PlZonkey(pl.LightningModule):
    def __init__(self, writer=None):
        super().__init__()
        self.automatic_optimization = False
        # Microbatches since the last optimizer step (Config.GRAD_ACCUMULATION_STEPS). Not saved:
        # a checkpoint holds no half-accumulated gradient, so a restored run starts a new cycle.
        self._accumulated = 0
        self.model = Zonkey()
        self.model.compile()
        if getattr(Config, "COMPILE_TRANSFORMER_STACKS", False):
            # The denoise passes run outside dynamo (torch.utils.checkpoint disables it for
            # everything it calls, and in "passes" scope the pass is wrapped in
            # torch._dynamo.disable), so the stacks inside them ran uncompiled, about half of
            # all compute. A module compiled in place still runs compiled there; called from
            # an already compiled frame it is simply inlined. Parameter names are unchanged.
            for layer in self.model.layers:
                for stack in (layer.compressor, layer.decompressor, layer.denoiser):
                    stack.compile()
            # Every stack shares nn.Module._call_impl, and each level, grad mode and batch
            # shape is its own compiled variant: the default limit of 8 per frame would be
            # used up and the rest would silently run uncompiled.
            torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 256)
            if hasattr(torch._dynamo.config, "cache_size_limit"):
                torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 256)
        self.tb_writer = writer
        # Only rank 0 keeps a persistent EMA. For distributed sampling, each
        # worker borrows the same weights for the duration of the print.
        self.use_ema = bool(getattr(Config, "USE_EMA", False)) and int(os.environ.get("LOCAL_RANK", "0")) == 0
        self.ema_decay = float(getattr(Config, "EMA_DECAY", 0.999))
        self.extra_ema_decays = self._parse_extra_ema_decays(self.ema_decay)
        self.ema_update_every = max(1, int(getattr(Config, "EMA_UPDATE_EVERY", 1)))
        self._ema = None  # lazily initialized list parallel to trainable params
        self._extra_emas = {}  # {decay_float: list[Tensor]} for secondary EMAs on rank 0
        # Added to global_step for the LR schedule and TensorBoard steps. run_trainer sets it
        # to the checkpoint's step on a weights-only resume (Lightning restarts global_step at 0).
        self._schedule_offset = int(getattr(Config, "LR_SCHEDULE_OFFSET", 0) or 0)
        self._run_start_step = 0
        self._freeze_state = None
        self._validate_schedule()

    def _validate_schedule(self):
        starts = Config.FREEZE_ENCODER_FROM
        if starts is not None and (
            not isinstance(starts, (list, tuple)) or len(starts) > len(self.model.layers)
            or any(s is not None and (type(s) is not int or s < 0) for s in starts)
        ):
            raise ValueError("FREEZE_ENCODER_FROM needs nonnegative integer steps or null, one per level")
        if type(Config.EXTENDED_GRADIENTS_FROM_STEP) is not int or Config.EXTENDED_GRADIENTS_FROM_STEP < 0:
            raise ValueError("EXTENDED_GRADIENTS_FROM_STEP needs a nonnegative integer step")
        tail = Config.LR_EXPONENTIAL_TAIL
        if tail is not None and (
            str(Config.LR_SCHEDULE).lower() != "exponential"
            or not isinstance(tail, dict) or set(tail) != {"end_step", "end_ratio"}
            or type(tail["end_step"]) is not int or tail["end_step"] <= Config.LR_DECAY_STEPS
            or type(tail["end_ratio"]) not in (float, int)
            or not 0 < tail["end_ratio"] <= Config.MIN_LR_RATIO
        ):
            raise ValueError("LR_EXPONENTIAL_TAIL needs exponential decay, end_step after LR_DECAY_STEPS "
                             "and 0 < end_ratio <= MIN_LR_RATIO")

    # ---- several GPUs (Config.NUM_GPUS) ----
    @staticmethod
    def _world():
        return dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    def _is_rank_zero(self):
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            return bool(trainer.is_global_zero)
        return int(os.environ.get("LOCAL_RANK", "0")) == 0

    def _average_gradients(self):
        """Replace every gradient by its mean over the ranks: the gradient of the mean loss over all
        the GPUs' documents. Averaged in 64 MiB float32 buckets (~64 MiB peak instead of 0.74 GiB
        for all 185M parameters at once). A parameter one rank did not use (no gradient there)
        counts as zero, as the optimizers treat it on one GPU. Every rank then takes the identical
        optimizer step."""
        world = self._world()
        if world <= 1:
            return
        params = [p for p in self.model.parameters() if p.requires_grad]
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        bucket_limit = 16 * 1024 * 1024  # 64 MiB in float32 elements
        bucket, bucket_elems = [], 0

        def flush_bucket():
            if not bucket:
                return
            flat = torch.cat([p.grad.reshape(-1).float() for p in bucket])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world)
            offset = 0
            for p in bucket:
                n = p.numel()
                p.grad.copy_(flat[offset:offset + n].view_as(p.grad))
                offset += n
            bucket.clear()

        for p in params:
            n = p.numel()
            if bucket and bucket_elems + n > bucket_limit:
                flush_bucket()
                bucket_elems = 0
            bucket.append(p)
            bucket_elems += n
        flush_bucket()

    @torch.no_grad()
    def _resync_parameters(self, log_step):
        """Every DDP_RESYNC_EVERY_N_STEPS: the largest absolute difference between any rank's
        parameters and rank 0's (ddp/param_spread; identical steps on identical gradients should
        give 0 or rounding), then rank 0's parameters on every rank. Bucketed into 64 MiB chunks
        so resync allocates ~0.12 GiB instead of 2x full model size (~2 GiB). The optimizer buffers
        are not copied: they are built from the same averaged gradients."""
        every = int(getattr(Config, "DDP_RESYNC_EVERY_N_STEPS", 0) or 0)
        world = self._world()
        if world <= 1 or every <= 0 or int(self.global_step) <= 0 or int(self.global_step) % every != 0:
            return
        params = list(self.model.parameters())
        bucket_limit = 16 * 1024 * 1024  # 16M fp32 elements = 64 MiB per buffer
        bucket = []
        bucket_elems = 0
        max_spread = params[0].new_zeros((1,), dtype=torch.float32)

        def flush_resync():
            nonlocal max_spread
            if not bucket:
                return
            own = torch.cat([p.detach().reshape(-1).float() for p in bucket])
            ref = own.clone()
            dist.broadcast(ref, src=0)
            local_max = (own - ref).abs().max().reshape(1)
            max_spread = torch.maximum(max_spread, local_max)
            if not self._is_rank_zero():
                offset = 0
                for p in bucket:
                    n = p.numel()
                    p.copy_(ref[offset:offset + n].view_as(p))
                    offset += n
            bucket.clear()

        for p in params:
            n = p.numel()
            if bucket and bucket_elems + n > bucket_limit:
                flush_resync()
                bucket_elems = 0
            bucket.append(p)
            bucket_elems += n
        flush_resync()
        dist.all_reduce(max_spread, op=dist.ReduceOp.MAX)
        if self._is_rank_zero():
            print(f"ddp: step {int(self.global_step)}, largest parameter difference between the {world} ranks "
                  f"before copying rank 0's: {float(max_spread.item()):.3e}")
            if self.tb_writer is not None:
                self.tb_writer.add_scalar("ddp/param_spread", float(max_spread.item()), log_step)

    def _mean_over_ranks(self, total_loss, progress_total, progress_levels):
        """loss/total, loss/progress and its per-level parts as means over the ranks (floats;
        None where no rank has the level). Every rank must call this in the same steps."""
        vals = [total_loss.detach().float().reshape(()), progress_total.detach().float().reshape(())]
        have = [1.0, 1.0]
        for v in progress_levels:
            vals.append(v.detach().float().reshape(()) if v is not None else total_loss.new_zeros(()).float())
            have.append(0.0 if v is None else 1.0)
        packed = torch.stack(vals + [total_loss.new_tensor(h).float() for h in have])
        if self._world() > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        k = len(vals)
        sums, counts = packed[:k].tolist(), packed[k:].tolist()
        means = [(x / c if c > 0 else None) for x, c in zip(sums, counts)]
        return means[0], means[1], means[2:]

    def _ema_params(self):
        # Fixed at the first call: the EMA list must not change when levels are frozen for a while
        # (FREEZE_LEVELS_UNTIL) or the interface freezes the child level during a forward.
        if getattr(self, "_ema_param_list", None) is None:
            self._ema_param_list = [p for p in self.model.parameters() if p.requires_grad]
        return self._ema_param_list

    @torch.no_grad()
    def _apply_level_freezing(self, step: int):
        """Reconstruct the active stages from the absolute step, including on mid-stage resume.

        A permanently fixed encoder still runs the whole level, including its decoder losses.
        Only fully frozen levels take the encode-only shortcut. Keep the optimizer and EMA
        parameter order intact throughout, including on ranks without EMA buffers.
        """
        until = Config.FREEZE_LEVELS_UNTIL or ()
        starts = Config.FREEZE_ENCODER_FROM or ()
        if not until and not starts and self._freeze_state is None:
            return
        highest = max((i for i, s in enumerate(starts) if s is not None and step >= s), default=-1)
        temporary = {i for i, s in enumerate(until) if s and step < int(s)}
        state = (highest, temporary)
        if state == self._freeze_state:
            return
        # Layers share registered references to their children. named_parameters() yields
        # each tensor once under its original owner, unlike layer.parameters().
        indices = {id(p): i for i, p in enumerate(self._ema_params())}
        for name, p in self.model.named_parameters():
            if id(p) not in indices:  # intrinsically fixed, e.g. compressor_cls_existence_probs
                continue
            cn = name.removeprefix("_orig_mod.")
            level = self._param_level(cn)
            permanent = level < highest or (level == highest and self._is_encode_param(cn))
            p.requires_grad_(not (permanent or level in temporary))
            if not p.requires_grad:
                p.grad = None
            if permanent:
                # Keep the online vocabulary unchanged at the transition. Both evaluation
                # averages should read that exact vocabulary from the first frozen step.
                for buf in (self._ema, *self._extra_emas.values()):
                    if buf is not None:
                        buf[indices[id(p)]].copy_(p)
        for i, layer in enumerate(self.model.layers):
            layer.frozen = i < highest or i in temporary
        self._freeze_state = state
        if self._is_rank_zero():
            print(f"step {step}: fixed encoders through level {highest if highest >= 0 else 'none'}, "
                  f"fully frozen levels {[i for i, layer in enumerate(self.model.layers) if layer.frozen]}")

    @staticmethod
    def _parse_extra_ema_decays(primary_decay: float) -> tuple[float, ...]:
        raw = getattr(Config, "EXTRA_EMA_DECAYS", None)
        if raw is None:
            return ()
        items = [raw] if isinstance(raw, (int, float)) else list(raw)
        out = []
        for d in items:
            if d is None:
                continue
            fd = float(d)
            if abs(fd - primary_decay) > 1e-12 and all(abs(fd - prev) > 1e-12 for prev in out):
                out.append(fd)
        return tuple(out)

    def load_ema_state(self, ema_state):
        """Restore EMA weights only if they match the current parameter list exactly;
        otherwise (architecture changed) the EMA restarts from the current weights."""
        params = self._ema_params()
        if (ema_state is not None and len(ema_state) == len(params)
                and all(tuple(e.shape) == tuple(p.shape) for e, p in zip(ema_state, params))):
            self._ema = [e.clone() for e in ema_state]
            return True
        if ema_state is not None:
            print("EMA state does not match the current parameters; EMA restarts from the current weights")
        self._ema = None
        return False

    def load_extra_ema_states(self, extra_states, fallback_ema=None):
        """Restore secondary EMA buffers (Config.EXTRA_EMA_DECAYS). Any newly configured decay
        missing from an older single-EMA checkpoint is warm-started from `fallback_ema` when given."""
        self._extra_emas = {}
        if not self.extra_ema_decays:
            return True
        params = self._ema_params()
        ok = True
        raw_map = extra_states if isinstance(extra_states, dict) else {}
        for d in self.extra_ema_decays:
            matched = None
            for k, v in raw_map.items():
                try:
                    if abs(float(k) - d) <= 1e-12:
                        matched = v
                        break
                except (TypeError, ValueError):
                    continue
            if (matched is not None and len(matched) == len(params)
                    and all(tuple(e.shape) == tuple(p.shape) for e, p in zip(matched, params))):
                self._extra_emas[d] = [e.clone() for e in matched]
            elif (fallback_ema is not None and len(fallback_ema) == len(params)
                  and all(tuple(e.shape) == tuple(p.shape) for e, p in zip(fallback_ema, params))):
                self._extra_emas[d] = [e.clone() for e in fallback_ema]
                print(f"Initialized extra EMA (decay={d:g}) from primary EMA (decay={self.ema_decay:g})")
            else:
                ok = False
        return ok

    def _schedule_step(self):
        return int(self.global_step) + int(self._schedule_offset)

    @torch.no_grad()
    def _ema_update(self):
        # EMA lives on the parameters' device (~1 GB at 258M params). The old CPU copy moved
        # every parameter GPU->CPU on every step. The decay is compounded over
        # EMA_UPDATE_EVERY so the EMA horizon does not depend on the update interval.
        params = [p.detach() for p in self._ema_params()]
        if self._ema is None:
            self._ema = [p.float().clone() for p in params]
        else:
            if self._ema[0].device != params[0].device:
                self._ema = [e.to(device=p.device, dtype=torch.float32) for e, p in zip(self._ema, params)]
            weight = 1.0 - self.ema_decay ** self.ema_update_every
            torch._foreach_lerp_(self._ema, params, weight)
        for d in self.extra_ema_decays:
            buf = self._extra_emas.get(d)
            if buf is None:
                self._extra_emas[d] = [p.float().clone() for p in params]
            else:
                if buf[0].device != params[0].device:
                    buf = [e.to(device=p.device, dtype=torch.float32) for e, p in zip(buf, params)]
                    self._extra_emas[d] = buf
                w_d = 1.0 - d ** self.ema_update_every
                torch._foreach_lerp_(buf, params, w_d)

    def _select_ema_buffer(self, decay=None):
        if decay is None or abs(float(decay) - self.ema_decay) <= 1e-12:
            return self._ema
        target = float(decay)
        for d, buf in self._extra_emas.items():
            if abs(d - target) <= 1e-12:
                return buf
        raise KeyError(f"EMA decay {decay} not available (loaded: {[self.ema_decay, *self._extra_emas.keys()]})")

    @contextlib.contextmanager
    def _ema_swapped(self, broadcast=False, decay=None):
        """Temporarily use rank 0's evaluation weights and restore each rank's own weights."""
        ema_buf = self._select_ema_buffer(decay) if self.use_ema else None
        use_ema = self.use_ema and ema_buf is not None
        if not use_ema and not broadcast:
            yield
            return
        params = self._ema_params()
        backup = [p.detach().clone() for p in params]
        try:
            if use_ema:
                for p, e in zip(params, ema_buf):
                    p.data.copy_(e.to(device=p.device, dtype=p.dtype))
            if broadcast:
                for p in params:
                    dist.broadcast(p.detach(), src=0)
            yield
        finally:
            for p, b in zip(params, backup):
                p.data.copy_(b)

    def on_save_checkpoint(self, checkpoint):
        if self.use_ema and self._ema is not None:
            checkpoint["ema_state"] = [e.detach().cpu() for e in self._ema]
        if self.use_ema and self._extra_emas:
            checkpoint["extra_ema_states"] = {
                f"{d:g}": [e.detach().cpu() for e in buf]
                for d, buf in self._extra_emas.items() if buf is not None
            }
        checkpoint["optimizer_layout_version"] = 2
        # The schedule step at save time, so a weights-only resume can continue the LR curve.
        checkpoint["schedule_step"] = self._schedule_step()
        checkpoint["text_encoding"] = str(getattr(Config, "TEXT_ENCODING", "latin1")).lower()
        checkpoint["wiki_lang"] = str(getattr(Config, "WIKI_LANG", "20231101.en"))
        # The document order and the position in it (several GPUs), so that a run restored from
        # this file continues the order instead of starting it again (scripts/run_trainer.py).
        # A loader without a seeded order (no sampler of ours): recorded as such (seed None).
        sampler = getattr(self, "_data_sampler", None)
        if getattr(self, "_trainer", None) is not None:
            progress = self.trainer.fit_loop.epoch_loop.batch_progress.current
            checkpoint["data_state"] = (
                sampler.state(self.trainer.current_epoch, progress.processed) if sampler is not None
                else {"seed": None, "epoch": int(self.trainer.current_epoch), "consumed_batches": int(progress.processed)})

    def calibrate_memory(self, num_gpus: int | None = None):
        """Run a worst-case forward+backward pass to measure peak GPU memory.
        
        Forces all SegmentSplitters to produce the maximum number of segments,
        creates a synthetic batch, and measures the actual peak memory usage.
        Returns True if the worst-case batch fits in GPU memory.
        """
        if not torch.cuda.is_available():
            print("Memory calibration requires CUDA.")
            return True

        device = Config.DEVICE
        self.to(device)
        print("\n--- Memory Calibration (worst-case batch) ---")
        for i, layer in enumerate(self.model.layers):
            print(f"  Level {i}: max_sequences={layer.segment_splitter.max_num_sentences}, "
                  f"seq_len={Config.MAX_SEQ_LENGTHS[i]}, d_model={Config.D_MODEL[i]}")

        # Force all splitters to produce maximum segments
        for layer in self.model.layers:
            layer.segment_splitter.force_max_segments = True

        # Create synthetic batch (random token IDs, full length, all positions real)
        fake_texts = torch.randint(
            1, Config.TOKENIZER_VOCAB_SIZE_CHARS,
            (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0]), device=device)
        batch = {"full_texts": fake_texts}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        oom = False
        try:
            # Full forward pass
            leveled_compressed, leveled_losses = self.model.forward(batch)

            # Replicate the same loss aggregation as training_step
            total_loss, _ = aggregate_leveled_losses(leveled_losses)

            # Full backward pass (this is where peak memory usually occurs)
            total_loss.backward()
            torch.cuda.synchronize()

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                oom = True
            else:
                raise
        finally:
            # Restore normal splitter behaviour
            for layer in self.model.layers:
                layer.segment_splitter.force_max_segments = False
            # Cleanup
            self.zero_grad(set_to_none=True)
            del batch, fake_texts
            torch.cuda.empty_cache()

        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if oom:
            print(f"\n  RESULT: OOM! Worst-case batch exceeds GPU memory ({total_gb:.1f} GB).")
            print(f"  -> Reduce MAX_SEQUENCES_PER_BATCH or other size parameters.\n")
            return False
        else:
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            num_gpus = max(1, int(num_gpus if num_gpus is not None else (getattr(Config, "NUM_GPUS", 1) or 1)))
            param_bytes = sum(p.numel() * 4 for p in self.model.parameters() if p.requires_grad)
            # Estimate lazy optimizer state (1x fp32 momentum for 2D Muon matrices, 2x fp32 moments
            # for AdamW parameters) when calibrate_memory() runs before the first optimizer step.
            adam_head_names = (
                "bos_layer.", "classification_head.", "signal_coherence.",
                "segment_splitter.bos_classifier.proj.", "stitcher.score_linear.", "stitcher.proj.",
            )
            opt_bytes = 0
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                is_muon = (
                    bool(getattr(Config, "USE_MUON", False))
                    and p.ndim == 2 and min(p.shape) > 1
                    and "token_embedding_layer." not in name
                    and not any(f in name for f in adam_head_names)
                )
                opt_bytes += p.numel() * 4 * (1 if is_muon else 2)
                if is_muon and bool(getattr(Config, "MUON_NEURON_NORM", False)):
                    opt_bytes += p.shape[0] * 4
            # Rank 0 in multi-GPU also holds (num_gpus - 1) ~0.52 GB NCCL peer contexts, EMA (~1x fp32
            # params if not yet initialized), optimizer state (~opt_gb), and one 64 MiB collective bucket.
            nccl_gb = (num_gpus - 1) * 0.52 + 0.064 if num_gpus > 1 else 0.0
            unallocated_emas = (0 if (self._ema and self._ema[0].is_cuda) else 1) + sum(
                0 if (self._extra_emas.get(d) and self._extra_emas[d][0].is_cuda) else 1
                for d in self.extra_ema_decays
            )
            ema_gb = (unallocated_emas * param_bytes / 1024**3) if getattr(Config, "USE_EMA", False) else 0.0
            opt_gb = opt_bytes / 1024**3
            est_rank0_gb = peak_gb + opt_gb + nccl_gb + ema_gb
            self._last_calibrate_est_rank0_gb = round(est_rank0_gb, 2)
            pct = 100 * est_rank0_gb / total_gb
            print(f"\n  Peak memory (1-GPU fwd+bwd): {peak_gb:.2f} GB / {total_gb:.2f} GB")
            print(f"  Est. steady-state Rank-0 ({num_gpus} GPU): {est_rank0_gb:.2f} GB / {total_gb:.2f} GB ({pct:.1f}%) "
                  f"[+{opt_gb:.2f} GB opt, +{ema_gb:.2f} GB EMA, +{nccl_gb:.2f} GB NCCL]")
            print(f"  Headroom:                    {total_gb - est_rank0_gb:.2f} GB")
            if pct > 95:
                print(f"  WARNING: >95% estimated Rank-0 usage. Likely to OOM on worst-case batches.")
                return False
            elif pct > 88:
                print(f"  CAUTION: >88% usage. Monitor Rank-0 headroom closely.")
            else:
                print(f"  Looks safe for training.")
            print()
            return True

    def on_train_start(self):
        # Warmup restarts on EVERY run start (fresh or resumed): restored optimizer state
        # can be stale, so the LR is eased back in (RESUME_WARMUP_STEPS after a resume).
        self._run_start_step = int(self.global_step)
        factor = self._lr_factor()
        for opt in self.trainer.optimizers:
            for group in opt.param_groups:
                # Lightning restored optimizer state clobbers base_lr with the OLD
                # checkpoint value; re-assert it from the CURRENT config (peak LRs).
                group["base_lr"] = (Config.MUON_LR if group.get("use_muon")
                                    else Config.LEARNING_RATE) * float(group.get("level_lr_scale", 1.0))
                group["lr"] = group["base_lr"] * factor
        tail = Config.LR_EXPONENTIAL_TAIL
        final_step = tail["end_step"] if tail else Config.LR_DECAY_STEPS
        final_ratio = tail["end_ratio"] if tail else Config.MIN_LR_RATIO
        print(f"LR schedule: {Config.LR_SCHEDULE}, schedule step {self._schedule_step()}, "
              f"factor {factor:.6g}, horizon {final_step}, floor {final_ratio}")
        if int(getattr(Config, "SAMPLE_METRIC_SAMPLES", 0) or 0) > 0 and self._is_rank_zero():
            self._word_list()      # read or built now: a missing word list shows at the start, not at the first print

    def _lr_factor(self):
        """LR multiplier for both optimizer groups (Muon and Adam keep their own base LR).

        warmup: linear over the first steps of THIS run (WARMUP_STEPS for a fresh run,
        RESUME_WARMUP_STEPS after a resume), times the schedule evaluated at the schedule
        step (global_step + offset), so a resumed run continues the same curve instead of
        restarting it. cosine: from 1 down to MIN_LR_RATIO over LR_DECAY_STEPS, then flat.
        exponential: the same endpoints, multiplied by a constant factor every step.
        """
        since_start = int(self.global_step) - int(getattr(self, "_run_start_step", 0))
        resumed = (int(getattr(self, "_run_start_step", 0)) + int(self._schedule_offset)) > 0
        warmup = int(getattr(Config, "RESUME_WARMUP_STEPS", 0)) if resumed else int(getattr(Config, "WARMUP_STEPS", 0))
        warm = min(1.0, (since_start + 1) / max(1, warmup))
        schedule = str(getattr(Config, "LR_SCHEDULE", "cosine")).lower()
        if schedule == "constant":
            return warm
        step = self._schedule_step()
        progress = min(1.0, step / max(1, int(Config.LR_DECAY_STEPS)))
        floor = float(Config.MIN_LR_RATIO)
        if schedule == "exponential":
            tail = Config.LR_EXPONENTIAL_TAIL
            if tail is not None and step >= Config.LR_DECAY_STEPS:
                elapsed = step - Config.LR_DECAY_STEPS
                fraction = min(1.0, elapsed / (tail["end_step"] - Config.LR_DECAY_STEPS))
                return warm * floor * (tail["end_ratio"] / floor) ** fraction
            return warm * floor ** progress
        cosine = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return warm * cosine

    def _warmup_factor(self):
        # Kept for backward compatibility; the schedule lives in _lr_factor.
        return self._lr_factor()

    @staticmethod
    def _param_level(name: str) -> int:
        if name.startswith(("layers.", "parent_time_tokens.")):
            return int(name.split(".")[1])
        return 0  # token_embedding_layer

    @staticmethod
    def _is_encode_param(name: str) -> bool:
        return name.startswith("token_embedding_layer.") or any(f in name for f in ENCODE_PARAM_FRAGMENTS)

    @staticmethod
    def _encode_scale_for_level(lvl: int | None) -> float:
        raw = getattr(Config, "ENCODE_LR_SCALE", None)
        if raw is None:
            return 1.0
        if isinstance(raw, (list, tuple)):
            if not raw:
                return 1.0
            idx = 0 if lvl is None else lvl
            val = raw[idx] if idx < len(raw) else raw[-1]
            return 1.0 if val is None else float(val)
        return float(raw)

    def _collect_muon_layout(self):
        """Deterministic Muon/Adam parameter split and per-(level, encode) group specs."""
        hidden_matrix_params = []
        other_params = []
        adam_head_names = (
            "bos_layer.",
            "classification_head.",
            "signal_coherence.",
            "segment_splitter.bos_classifier.proj.",
            "stitcher.score_linear.",
            "stitcher.proj.",
        )
        level_of = {}
        encode_of = {}
        for name, p in self.model.named_parameters():
            cname = name[len("_orig_mod."):] if name.startswith("_orig_mod.") else name
            level_of[id(p)] = self._param_level(cname)
            encode_of[id(p)] = self._is_encode_param(cname)
            if p.requires_grad:
                use_muon = (
                    p.ndim == 2
                    and min(p.shape) > 1
                    and "token_embedding_layer." not in name
                    and not any(fragment in name for fragment in adam_head_names)
                )
                if use_muon:
                    hidden_matrix_params.append(p)
                else:
                    other_params.append(p)

        scales = list(getattr(Config, "LEVEL_LR_SCALE", None) or [])
        per_level = any(float(s) != 1.0 for s in scales)
        raw_enc = getattr(Config, "ENCODE_LR_SCALE", None)
        if isinstance(raw_enc, (list, tuple)):
            per_encode = any(v is not None and float(v) != 1.0 for v in raw_enc)
            per_level = per_level or (per_encode and len({self._encode_scale_for_level(i) for i in range(len(self.model.layers))}) > 1)
        else:
            per_encode = raw_enc is not None and float(raw_enc) != 1.0

        all_trainable = hidden_matrix_params + other_params
        lvl_buckets = sorted({level_of[id(p)] for p in all_trainable}) if per_level else [None]
        enc_buckets = [False, True] if per_encode else [None]

        group_specs = []
        for lvl in lvl_buckets:
            lvl_s = float(scales[lvl]) if (per_level and lvl is not None and lvl < len(scales)) else 1.0
            for enc_flag in enc_buckets:
                enc_s = self._encode_scale_for_level(lvl) if enc_flag is True else 1.0
                s = lvl_s * enc_s
                is_enc = bool(enc_flag)
                hm = [
                    p for p in hidden_matrix_params
                    if (lvl is None or level_of[id(p)] == lvl)
                    and (enc_flag is None or encode_of[id(p)] == enc_flag)
                ]
                ot = [
                    p for p in other_params
                    if (lvl is None or level_of[id(p)] == lvl)
                    and (enc_flag is None or encode_of[id(p)] == enc_flag)
                ]
                if hm:
                    group_specs.append((hm, True, s, is_enc))
                if ot:
                    group_specs.append((ot, False, s, is_enc))
        return hidden_matrix_params, other_params, group_specs

    def can_migrate_parent_time_tokens(self, checkpoint: dict) -> bool:
        """True when checkpoint matches this model everywhere except missing newly enabled
        parent_time_tokens (zero-init 1-D AdamW vectors appended after self.layers), and its
        optimizer + EMA states can be migrated losslessly without resetting buffers."""
        if getattr(self.model, "parent_time_tokens", None) is None:
            return False
        own_sd = self.state_dict()
        ckpt_sd = checkpoint.get("state_dict", checkpoint)
        missing = set(own_sd.keys()) - set(ckpt_sd.keys())
        unexpected = set(ckpt_sd.keys()) - set(own_sd.keys())
        if not missing or unexpected:
            return False
        if not all("parent_time_tokens." in k for k in missing):
            return False
        if not all(tuple(ckpt_sd[k].shape) == tuple(own_sd[k].shape) for k in ckpt_sd):
            return False
        new_tok_params = list(self.model.parent_time_tokens)
        new_tok_ids = {id(p) for p in new_tok_params}
        n_new = len(new_tok_params)
        ema_params = self._ema_params()
        if len(ema_params) < n_new or [id(p) for p in ema_params[-n_new:]] != [id(p) for p in new_tok_params]:
            return False
        old_ema = checkpoint.get("ema_state")
        if old_ema is not None:
            if len(old_ema) + n_new != len(ema_params):
                return False
            if not all(tuple(e.shape) == tuple(p.shape) for e, p in zip(old_ema, ema_params[:-n_new])):
                return False
        opt_states = checkpoint.get("optimizer_states", [])
        if not opt_states:
            return True
        if checkpoint.get("optimizer_layout_version", 1) != 2:
            return False
        opt_state = opt_states[0]
        old_groups = opt_state.get("param_groups", [])
        if not Config.USE_MUON:
            return False
        all_hm, all_ot, group_specs = self._collect_muon_layout()
        if any(id(p) in new_tok_ids for p in all_hm):
            return False
        old_ot = [p for p in all_ot if id(p) not in new_tok_ids]
        old_specs = [([p for p in ps if id(p) not in new_tok_ids], um) for ps, um, _, _ in group_specs]
        old_specs = [(len(ps), um) for ps, um in old_specs if ps]
        old_sig = [(len(g.get("params", [])), bool(g.get("use_muon", False))) for g in old_groups]
        if old_sig == old_specs:
            return True
        return (
            len(old_groups) == 2
            and bool(old_groups[0].get("use_muon", False))
            and not bool(old_groups[1].get("use_muon", False))
            and len(old_groups[0].get("params", [])) == len(all_hm)
            and len(old_groups[1].get("params", [])) == len(old_ot)
        )

    def migrate_checkpoint_for_parent_time_tokens(self, checkpoint: dict) -> dict:
        """In-place lossless migration adding zero-initialized parent_time_tokens to state_dict,
        ema_state, and the 1-D AdamW optimizer param_group while preserving 100% of existing
        NorMuon momentum/variance, AdamW moments/step, and EMA tensors bit-for-bit."""
        if not self.can_migrate_parent_time_tokens(checkpoint):
            raise RuntimeError("Checkpoint cannot be losslessly migrated for parent_time_tokens")
        own_sd = self.state_dict()
        ckpt_sd = checkpoint["state_dict"]
        for k in sorted(set(own_sd.keys()) - set(ckpt_sd.keys())):
            ckpt_sd[k] = torch.zeros_like(own_sd[k], device="cpu")
        new_tok_params = list(self.model.parent_time_tokens)
        new_tok_ids = {id(p) for p in new_tok_params}
        if checkpoint.get("ema_state") is not None:
            checkpoint["ema_state"] = list(checkpoint["ema_state"]) + [
                torch.zeros(p.shape, dtype=torch.float32, device="cpu") for p in new_tok_params
            ]
        if isinstance(checkpoint.get("extra_ema_states"), dict):
            checkpoint["extra_ema_states"] = {
                k: list(v) + [torch.zeros(p.shape, dtype=torch.float32, device="cpu") for p in new_tok_params]
                for k, v in checkpoint["extra_ema_states"].items() if v is not None
            }
        opt_states = checkpoint.get("optimizer_states", [])
        if opt_states:
            opt_state = opt_states[0]
            old_groups = opt_state["param_groups"]
            all_hm, all_ot, group_specs = self._collect_muon_layout()
            old_ot = [p for p in all_ot if id(p) not in new_tok_ids]
            old_specs_ps = [([p for p in ps if id(p) not in new_tok_ids], um) for ps, um, _, _ in group_specs]
            old_specs_ps = [(ps, um) for ps, um in old_specs_ps if ps]
            old_sig = [(len(g.get("params", [])), bool(g.get("use_muon", False))) for g in old_groups]
            old_id_of = {}
            if old_sig == [(len(ps), um) for ps, um in old_specs_ps]:
                for (ps, _), g in zip(old_specs_ps, old_groups):
                    for p, old_pid in zip(ps, g["params"]):
                        old_id_of[id(p)] = old_pid
            else:
                for p, old_pid in zip(all_hm, old_groups[0]["params"]):
                    old_id_of[id(p)] = old_pid
                for p, old_pid in zip(old_ot, old_groups[1]["params"]):
                    old_id_of[id(p)] = old_pid
            tmpl_opt = self.configure_optimizers()["optimizer"]
            tmpl_sd = tmpl_opt.state_dict()
            old_state = opt_state.get("state", {})
            new_state = {}
            for (ps, _, _, _), tmpl_g in zip(group_specs, tmpl_sd["param_groups"]):
                for p, new_pid in zip(ps, tmpl_g["params"]):
                    if id(p) in new_tok_ids:
                        continue  # lazy-initialized to exp_avg=0, exp_avg_sq=0, step=0 on first step
                    old_pid = old_id_of[id(p)]
                    if old_pid in old_state:
                        new_state[new_pid] = old_state[old_pid]
                    elif str(old_pid) in old_state:
                        new_state[new_pid] = old_state[str(old_pid)]
            opt_state["param_groups"] = tmpl_sd["param_groups"]
            opt_state["state"] = new_state
        return checkpoint

    def can_load_or_remap_optimizer_state(self, optimizer_states) -> bool:
        """True when saved optimizer_states either match the current param_groups layout directly
        or come from a canonical 2-group Muon+Adam checkpoint with the exact same parameters."""
        if not optimizer_states:
            return False
        opt_state = optimizer_states[0]
        old_groups = opt_state.get("param_groups", [])
        if not Config.USE_MUON:
            cur_groups = self.configure_optimizers()["optimizer"].param_groups
            return [len(g.get("params", [])) for g in old_groups] == [len(g["params"]) for g in cur_groups]
        all_hm, all_ot, group_specs = self._collect_muon_layout()
        cur_sig = [(len(ps), um) for ps, um, _, _ in group_specs]
        old_sig = [(len(g.get("params", [])), bool(g.get("use_muon", False))) for g in old_groups]
        if old_sig == cur_sig:
            return True
        return (
            len(old_groups) == 2
            and bool(old_groups[0].get("use_muon", False))
            and not bool(old_groups[1].get("use_muon", False))
            and len(old_groups[0].get("params", [])) == len(all_hm)
            and len(old_groups[1].get("params", [])) == len(all_ot)
        )

    def on_load_checkpoint(self, checkpoint):
        """Validate optimizer compatibility, remap 2-group -> split-group states if needed, and restore LRs."""
        # Check if optimizer type has changed
        optimizer_states_present = bool(checkpoint.get("optimizer_states"))
        checkpoint_had_muon = False
        if optimizer_states_present:
            # Try to detect if the checkpoint used Muon by checking for 'use_muon' in param_groups
            try:
                first_opt_state = checkpoint['optimizer_states'][0]
                if 'param_groups' in first_opt_state:
                    for group in first_opt_state['param_groups']:
                        if 'use_muon' in group:
                            checkpoint_had_muon = True
                            break
            except (KeyError, IndexError, TypeError):
                pass
        
        current_uses_muon = Config.USE_MUON
        optimizer_layout_changed = checkpoint.get("optimizer_layout_version", 1) != 2
        
        if optimizer_states_present and (
            checkpoint_had_muon != current_uses_muon
            or optimizer_layout_changed
            or not self.can_load_or_remap_optimizer_state(checkpoint["optimizer_states"])
        ):
            raise RuntimeError(
                "Checkpoint optimizer layout is incompatible. Use scripts/run_trainer.py "
                "with --load_weights_only; run_trainer also selects this automatically."
            )

        # Remap a canonical 2-group [Muon_all, Adam_all] optimizer state into split level/encode
        # param_groups (e.g. ENCODE_LR_SCALE = 0.1 fork from a 2-group checkpoint) while keeping
        # every parameter's saved momentum / Adam second-moment buffers intact.
        if optimizer_states_present and current_uses_muon:
            opt_state = checkpoint["optimizer_states"][0]
            old_groups = opt_state.get("param_groups", [])
            all_hm, all_ot, group_specs = self._collect_muon_layout()
            cur_sig = [(len(ps), um) for ps, um, _, _ in group_specs]
            old_sig = [(len(g.get("params", [])), bool(g.get("use_muon", False))) for g in old_groups]
            if old_sig != cur_sig and len(old_groups) == 2:
                old_id_of = {}
                for p, old_pid in zip(all_hm, old_groups[0]["params"]):
                    old_id_of[id(p)] = old_pid
                for p, old_pid in zip(all_ot, old_groups[1]["params"]):
                    old_id_of[id(p)] = old_pid
                tmpl_opt = self.configure_optimizers()["optimizer"]
                tmpl_sd = tmpl_opt.state_dict()
                old_state = opt_state.get("state", {})
                new_state = {}
                for (ps, _, _, _), tmpl_g in zip(group_specs, tmpl_sd["param_groups"]):
                    for p, new_pid in zip(ps, tmpl_g["params"]):
                        old_pid = old_id_of[id(p)]
                        if old_pid in old_state:
                            new_state[new_pid] = old_state[old_pid]
                        elif str(old_pid) in old_state:
                            new_state[new_pid] = old_state[str(old_pid)]
                opt_state["param_groups"] = tmpl_sd["param_groups"]
                opt_state["state"] = new_state
            elif old_sig == cur_sig:
                for group, (_, _, s, is_enc) in zip(old_groups, group_specs):
                    group["level_lr_scale"] = s
                    group["is_encode"] = is_enc

        # Overwrite the LR baked into the restored optimizer state with the CURRENT
        # config value. PyTorch's optimizer.load_state_dict() replaces param_groups
        # wholesale (keeping only `params`), so a stale `lr`/`base_lr` from the
        # checkpoint would otherwise silently override a changed config on resume.
        # Mutating the checkpoint dict here is ordering-independent — it always runs
        # before the restore applies.
        if 'optimizer_states' in checkpoint:
            for opt_state in checkpoint['optimizer_states']:
                for group in opt_state.get('param_groups', []):
                    new_lr = (Config.MUON_LR if group.get('use_muon') else Config.LEARNING_RATE) * float(group.get('level_lr_scale', 1.0))
                    group['lr'] = new_lr
                    group['base_lr'] = new_lr

        # Restore EMA weights if present (so EMA survives stop/resume).
        if self.use_ema and checkpoint.get("ema_state") is not None:
            self.load_ema_state(checkpoint["ema_state"])
        if self.use_ema and self.extra_ema_decays:
            self.load_extra_ema_states(checkpoint.get("extra_ema_states"), fallback_ema=self._ema)

        # Keep the LR schedule continuous if this checkpoint itself came from a
        # weights-only resume (its global_step restarted at 0 while the schedule did not).
        if "schedule_step" in checkpoint and not int(getattr(Config, "LR_SCHEDULE_OFFSET", 0) or 0):
            self._schedule_offset = max(0, int(checkpoint["schedule_step"]) - int(checkpoint.get("global_step", 0) or 0))

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()

        log_step = self._schedule_step()
        self._apply_level_freezing(log_step)
        # The price on boundaries (RATE_TERM "price" / "relative_price") comes in linearly over the
        # first RATE_PRICE_RAMP_STEPS steps of the schedule; the layers read Config.RATE_PRICE_SCALE.
        ramp = int(getattr(Config, "RATE_PRICE_RAMP_STEPS", 0) or 0)
        Config.RATE_PRICE_SCALE = min(1.0, log_step / ramp) if ramp > 0 else 1.0
        # The AR terms: off until AR_RAMP_START, then linearly in over AR_RAMP_STEPS.
        ar_start = int(getattr(Config, "AR_RAMP_START", 0) or 0)
        ar_ramp = int(getattr(Config, "AR_RAMP_STEPS", 0) or 0)
        Config.AR_SCALE = (min(1.0, max(0.0, (log_step - ar_start) / ar_ramp)) if ar_ramp > 0
                           else (1.0 if log_step >= ar_start else 0.0))
        diag_every = int(getattr(Config, "DIAGNOSTICS_EVERY_N_STEPS", 0) or 0)
        diag = diag_every > 0 and log_step % diag_every == 0
        for layer in self.model.layers:
            layer.diagnostics_this_step = diag
            layer.limit_gradients = log_step < Config.EXTENDED_GRADIENTS_FROM_STEP
            # The key of the auxiliary decoder rows' random stream: the step, and the microbatch
            # inside it (the step is the same for every microbatch of an accumulation cycle).
            layer.aux_step = log_step
            layer.aux_micro = self._accumulated

        leveled_compressed, leveled_losses = self.model.forward(batch)

        _print_step = None
        if getattr(self, "trainer", None) is not None:
            _print_step = int(self.trainer.global_step)
        else:
            _print_step = int(self.global_step)
        if _print_step <= 0:
            _print_step = int(batch_idx)

        _empty_every = int(getattr(Config, "EMPTY_CACHE_EVERY_N_STEPS", 4) or 0)
        if _empty_every > 0 and (self.global_step % _empty_every == 0):
            torch.cuda.empty_cache()  # Free fragmented memory

        should_log = (self.global_step % 5 == 0)
        total_loss, level_totals = aggregate_leveled_losses(leveled_losses)

        for l, losses in enumerate(leveled_losses):
            if (should_log or diag) and self.tb_writer is not None:
                for name, value in losses.items():
                    t = _as_loss_tensor(value)
                    if t is None:
                        continue
                    self.tb_writer.add_scalar(f"level_{l}/{name}", float(t.item()), log_step)
            if self.tb_writer is not None and level_totals[l] is not None:
                self.tb_writer.add_scalar(f"loss/_{l}", float(level_totals[l].item()), log_step)
        if diag and self.tb_writer is not None:
            # Hidden-matrix RMS per module: should flatten out with MUON_WEIGHT_DECAY
            # (without decay it grew to 10-40x the init scale by 885k).
            with torch.no_grad():
                for l, layer in enumerate(self.model.layers):
                    for name in ("compressor", "denoiser", "decompressor"):
                        rms = [p.detach().float().pow(2).mean().sqrt()
                               for p in getattr(layer, name).parameters() if p.ndim == 2 and min(p.shape) > 1]
                        if rms:
                            self.tb_writer.add_scalar(f"weights/level_{l}_{name}_rms", float(torch.stack(rms).mean()), log_step)



        # Scale loss for gradient accumulation
        scaled_loss = total_loss / Config.GRAD_ACCUMULATION_STEPS
        self.manual_backward(scaled_loss)

        # Push this batch's clean vectors into each layer's coverage queue AFTER backward,
        # so the queue is never mutated inside the gradient-checkpointed forward (which is
        # recomputed during backward and would otherwise see a changed count -> shape error).
        for layer in self.model.layers:
            layer.push_clean_to_queue()

        # The optimizer steps every GRAD_ACCUMULATION_STEPS microbatches (_accumulation_tick).
        should_step = self._accumulation_tick()

        if should_step:
            self._average_gradients()          # several GPUs: the mean gradient over all of them
            factor = self._lr_factor()
            for group in optimizer.param_groups:
                group["lr"] = group.get("base_lr", Config.LEARNING_RATE) * factor
            if Config.GRAD_CLIP_VAL > 0:
                self.clip_gradients(optimizer, gradient_clip_val=Config.GRAD_CLIP_VAL, gradient_clip_algorithm="norm")
            optimizer.step()
            optimizer.zero_grad()
            self._resync_parameters(log_step)
            if self.use_ema and (int(self.global_step) % self.ema_update_every == 0):
                self._ema_update()

        if should_log and (self.tb_writer is not None or self._world() > 1):
            # The fixed-task version of loss/total (see aggregate_progress). With several GPUs
            # these are means over all of them (every rank takes part, rank 0 writes).
            progress_total, progress_levels = aggregate_progress(leveled_losses)
            total_mean, progress_mean, level_means = self._mean_over_ranks(total_loss, progress_total, progress_levels)
        if should_log and self.tb_writer is not None:
            self.tb_writer.add_scalar("loss/total", total_mean, log_step)
            self.tb_writer.add_scalar("loss/progress", progress_mean, log_step)
            for l, value in enumerate(level_means):
                if value is not None:
                    self.tb_writer.add_scalar(f"loss/progress_{l}", value, log_step)
            # Learning rate of each group (Muon group first, as before; Adam group separately;
            # encode groups get an "_encode" suffix when ENCODE_LR_SCALE splits them out).
            lr_by_tag = {}
            for group in optimizer.param_groups:
                base_tag = "training/learning_rate" if group.get("use_muon", True) else "training/learning_rate_adam"
                tag = base_tag + ("_encode" if group.get("is_encode", False) else "")
                lr_by_tag[tag] = max(lr_by_tag.get(tag, 0.0), float(group["lr"]))
            for tag, lr_val in lr_by_tag.items():
                self.tb_writer.add_scalar(tag, lr_val, log_step)

        del total_loss, leveled_compressed, leveled_losses

        # Sample prints run after the optimizer step and the EMA update, so the forward's
        # activations are already freed, and the codes are re-encoded with the same (EMA)
        # weights that decode them; codes from the online forward decoded by EMA decoders
        # never occur in training or in real generation.
        self._print_samples(batch, _print_step)
        return None

    def _accumulation_tick(self) -> bool:
        """Counts this microbatch; True when the optimizer steps: every
        Config.GRAD_ACCUMULATION_STEPS microbatches since its last step. Not Lightning's batch
        index: a run restored at batch 9,772 with 8 microbatches per step would take its first
        step after 4 of them (9,776 is a multiple of 8) with the loss still divided by 8, and
        the gradients left over at the end of an epoch would join the next epoch's first step."""
        self._accumulated += 1
        if self._accumulated >= int(Config.GRAD_ACCUMULATION_STEPS):
            self._accumulated = 0
            return True
        return False

    def _print_samples(self, batch, _print_step):
        parallel = Config.SAMPLE_METRIC_ALL_RANKS and Config.SAMPLE_METRIC_SAMPLES > 0
        if not self._is_rank_zero() and not parallel:
            return
        every = int(Config.PRINT_EVERY_N_STEPS)
        if every > 0 and _print_step > 0 and _print_step % every == 0:
            device = self.model.token_embedding_layer.weight.device
            devices = [device] if device.type == "cuda" else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                _tb_text_buf = None
                _tb_redirect = None
                if self.tb_writer is not None:
                    _tb_text_buf = io.StringIO()

                    class _Tee:
                        def __init__(self, *streams):
                            self._streams = streams
                        def write(self, data):
                            for s in self._streams:
                                s.write(data)
                        def flush(self):
                            for s in self._streams:
                                if hasattr(s, "flush"):
                                    s.flush()

                    _real_stdout = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
                    _tb_redirect = contextlib.redirect_stdout(_Tee(_real_stdout, _tb_text_buf))
                else:
                    _tb_redirect = contextlib.nullcontext()

                with _tb_redirect, self._ema_swapped(broadcast=parallel and self._world() > 1):
                    # Complete all collectives before any rank-zero-only work.
                    if parallel:
                        draws = self._distributed_generation(Config.SAMPLE_METRIC_SAMPLES)
                        if not self._is_rank_zero():
                            return
                    for layer in self.model.layers:
                        layer.diagnostics_this_step = False
                        layer.aux_rows_off = True        # nothing is learnt from this forward
                    leveled_compressed, _ = self.model.forward(batch)
                    for layer in self.model.layers:
                        layer.aux_rows_off = False
                    # The real step already pushed its codes; these EMA codes must not be
                    # pushed into the queues at the next step.
                    for layer in self.model.layers:
                        layer._pending_clean_for_queue = None
                        layer._pending_ids_for_queue = None
                    sample_indices = torch.randperm(Config.TOKENIZER_VOCAB_SIZE_CHARS,device=Config.DEVICE)[:100]
                    sample_embeddings = self.model.token_embedding_layer(sample_indices)
                    normalized = F.normalize(sample_embeddings, p=2, dim=1)
                    cosine_sim_matrix = torch.mm(normalized, normalized.t())
                    mask = torch.triu(torch.ones_like(cosine_sim_matrix), diagonal=1).bool()
                    avg_cosine_sim = cosine_sim_matrix[mask].mean().item()
                    print("avg_cos_sim on embeddings",avg_cosine_sim)
                    texts = batch["full_texts"][0:1,0:100]
                    token_embeddings = self.model.token_embedding_layer(texts)
                    tokens_normalized = F.normalize(token_embeddings[0][0:100], dim=-1)  # (1, seq_len, d_model)
                    embeddings_normalized = F.normalize(self.model.token_embedding_layer.weight, dim=-1)  # (vocab_size, d_model)
                    logits = torch.matmul(tokens_normalized, embeddings_normalized.t())
                    best_token_idx = logits.argmax(dim=-1)
                    tokens_out = best_token_idx.tolist()
                    print("original doc start: ", self.model.token_ids_to_text(tokens_out))

                    # test to see if we make a reasonable split for the first word
                    denoised, existence_mask, is_real_inferred_final = self.model.layers[0].generate(num_diffusion_steps=0,fixed_compressed_vectors=leveled_compressed[0][0][0:1],noise_level=torch.tensor([0.0],device=Config.DEVICE))
                    tokens_normalized = F.normalize(denoised[0][0:Config.MAX_SEQ_LENGTHS[0]], dim=-1)  # (1, seq_len, d_model)
                    logits = torch.matmul(tokens_normalized, embeddings_normalized.t())
                    best_token_idx = logits.argmax(dim=-1)
                    tokens_out0 = best_token_idx.tolist()

                    denoised, existence_mask, is_real_inferred_final1 = self.model.layers[0].generate(num_diffusion_steps=0,fixed_compressed_vectors=leveled_compressed[0][0][1:2],noise_level=torch.tensor([0.0],device=Config.DEVICE))
                    tokens_normalized = F.normalize(denoised[0][0:Config.MAX_SEQ_LENGTHS[0]], dim=-1)  # (1, seq_len, d_model)
                    logits = torch.matmul(tokens_normalized, embeddings_normalized.t())
                    best_token_idx = logits.argmax(dim=-1)
                    tokens_out1 = best_token_idx.tolist()

                    denoised, existence_mask, is_real_inferred_final2 = self.model.layers[0].generate(num_diffusion_steps=0,fixed_compressed_vectors=leveled_compressed[0][0][2:3],noise_level=torch.tensor([0.0],device=Config.DEVICE))
                    tokens_normalized = F.normalize(denoised[0][0:Config.MAX_SEQ_LENGTHS[0]], dim=-1)  # (1, seq_len, d_model)
                    logits = torch.matmul(tokens_normalized, embeddings_normalized.t())
                    best_token_idx = logits.argmax(dim=-1)
                    tokens_out2 = best_token_idx.tolist()


                    print("level 0 text 0: ", self.model.token_ids_to_text(tokens_out0))
                    print("level 0 text 1: ", self.model.token_ids_to_text(tokens_out1))
                    print("level 0 text 2: ", self.model.token_ids_to_text(tokens_out2))
                    print("is_real_inferred text 0: ",[int(10000*x)/10000 for x in is_real_inferred_final[0][0:Config.MAX_SEQ_LENGTHS[0]].tolist()])
                    print("is_real_inferred text 1: ",[int(10000*x)/10000 for x in is_real_inferred_final1[0][0:Config.MAX_SEQ_LENGTHS[0]].tolist()])
                    print("is_real_inferred text 2: ",[int(10000*x)/10000 for x in is_real_inferred_final2[0][0:Config.MAX_SEQ_LENGTHS[0]].tolist()])

                    # Generate samples from all levels
                    sample_metrics = {}
                    n_metric_samples = int(getattr(Config, "SAMPLE_METRIC_SAMPLES", 0) or 0)
                    n_metric_docs = int(getattr(Config, "SAMPLE_METRIC_DOCS", 0) or 0)
                    for level in range(len(leveled_compressed)):
                        if level > 0:
                            print(f"decompressing CLEAN from level {level} (all levels @t=0): ")
                            self.model.generate_sequence_from_level_N(
                                level, num_diffusion_steps=0,
                                fixed_compressed_vectors=leveled_compressed[level][0][0:1],
                                noise_level=0.0,
                                lower_diffusion_steps=0, lower_t=0.0,
                                print_children=True)
                        else:
                            print(f"decompressing CLEAN from level {level}: ")
                            self.model.generate_sequence_from_level_N(
                                level, fixed_compressed_vectors=leveled_compressed[level][0][0:1],
                                noise_level=0.0)

                        if len(leveled_compressed[level]) > 1 and level > 0:
                            print(f"decompressing CLEAN from level {level} s2: ")
                            self.model.generate_sequence_from_level_N(
                                level, num_diffusion_steps=0,
                                fixed_compressed_vectors=leveled_compressed[level][0][1:2],
                                noise_level=0.0,
                                lower_diffusion_steps=0, lower_t=0.0)

                        print(f"decompressing from level {level} with {Config.NOISE_LAST_STEP_SIZE[level]} noise: ")
                        # Let generate add noise exactly once to the one code being decoded.
                        # The previous diagnostic pre-noised here and generate noised again.
                        _cv = Config.COMPRESSION_VECTORS[level]
                        _one_vec = leveled_compressed[level][0][0:1].view(1, _cv, -1)
                        self.model.generate_sequence_from_level_N(
                            level, fixed_compressed_vectors=_one_vec.view(1, -1),
                            noise_level=Config.NOISE_LAST_STEP_SIZE[level], lower_t=0.0)
                        print(f"random seq from level {level}: ")
                        if n_metric_samples > 0:
                            # Config.SAMPLE_METRIC_SAMPLES: that many samples in one batch, by the
                            # same sampler; the first is shown, all are scored.
                            try:
                                if parallel:
                                    if draws is not None:
                                        self._score_generation(level, draws[level], sample_metrics)
                                else:
                                    self._generation_metrics(level, n_metric_samples, sample_metrics)
                            except Exception:
                                import traceback
                                print(f"level {level}: the samples' measurement failed:\n{traceback.format_exc()}")
                        else:
                            # None: this level's SAMPLE_STEPS and SAMPLER (see default_config).
                            self.model.generate_sequence_from_level_N(
                                level, num_diffusion_steps=None, noise_level=1.0, lower_t=0.0)
                        if Config.USE_SELF_COND:
                            # The same sampler with the null self-condition at every step: the
                            # gap to the line above shows what self-conditioning does to samples.
                            print(f"random seq from level {level} (no self-cond): ")
                            self.model.generate_sequence_from_level_N(
                                level, num_diffusion_steps=None, noise_level=1.0,
                                lower_t=0.0, use_self_cond=False)

                    # Config.SAMPLE_METRIC_DOCS: documents rebuilt from each level's codes.
                    if n_metric_docs > 0:
                        try:
                            self._reconstruction_metrics(batch, leveled_compressed, n_metric_docs, sample_metrics)
                        except Exception:
                            import traceback
                            print(f"the rebuilt documents' measurement failed:\n{traceback.format_exc()}")

                    # AR pass (Config.AR_WEIGHT): continue the start of the batch's first document.
                    # A failure here is printed, not raised: a sample print must not end a run.
                    for level in range(1, len(self.model.layers)):
                        if getattr(self.model.layers[level], "ar_weight", 0.0) <= 0:
                            continue
                        try:
                            kids = leveled_compressed[level - 1][0]          # this level's children in doc 0
                            n_real = int((kids.abs().sum(-1) > 0).sum().item())
                            n_prompt = min(n_real, 8 if level == 1 else 4)
                            n_new = 32 if level == 1 else 12
                            with _eager_stacks():
                                print(f"AR level {level}: the prompt, {n_prompt} real children, decoded: ")
                                self.model.ar_generate_sequence_from_level_N(level, num_children=0, prompt=kids[:n_prompt])
                                print(f"AR level {level}: the real text after it ({n_new} children), decoded: ")
                                self.model.ar_generate_sequence_from_level_N(
                                    level, num_children=0, prompt=kids[n_prompt:min(n_real, n_prompt + n_new)])
                                print(f"AR level {level}: the AR continuation of the prompt ({n_new} children, no sampling noise): ")
                                self.model.ar_generate_sequence_from_level_N(level, num_children=n_new, prompt=kids[:n_prompt])
                                print(f"AR level {level}: from the start of a document ({n_new} children, no sampling noise): ")
                                self.model.ar_generate_sequence_from_level_N(level, num_children=n_new, prompt=None)
                        except Exception:
                            import traceback
                            print(f"AR level {level}: the sample print failed:\n{traceback.format_exc()}")

                    # Clean up generation artifacts to free GPU memory
                    del sample_indices, sample_embeddings, normalized, cosine_sim_matrix, mask
                    del texts, token_embeddings, tokens_normalized, embeddings_normalized, logits, best_token_idx

                    if self.tb_writer is not None and _tb_text_buf is not None:
                        _captured = _tb_text_buf.getvalue()
                        if _captured.strip():
                            # At the scalars' step (global_step + the resume offset), not global_step.
                            self.tb_writer.add_text("samples/generated", _captured, self._schedule_step())
                    if self.tb_writer is not None:
                        for _name, _value in sample_metrics.items():
                            self.tb_writer.add_scalar(f"samples/{_name}", float(_value), self._schedule_step())

    def _word_list(self):
        """The word list of utils/evaluation.py for the word rates of the sample prints (built once
        from 20k training documents and cached on disk). None when it cannot be had: the rates
        are then left out."""
        if not hasattr(self, "_eval_vocab"):
            try:
                from utils.evaluation import load_vocab
                self._eval_vocab = load_vocab()
            except Exception:
                import traceback
                print(f"no word list for the word rates of the sample prints:\n{traceback.format_exc()}")
                self._eval_vocab = None
        return self._eval_vocab

    def _generation_texts(self, level, n, seed=None):
        """Draw once per sampler, then decode the same codes with each assembly."""
        from utils.evaluation import decode_samples

        layer = self.model.layers[level]
        device = self.model.token_embedding_layer.weight.device

        def draw(refine):
            # The caller owns the RNG fork. Refinement itself is deterministic.
            # Replay the initial noise and every subsequent renoising draw.
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            return layer.generate(batch_size=n, noise_level=1.0, refine_children=refine)

        def decode(samples, assembly=None):
            return [self.model.token_ids_to_text(ids)
                    for ids in decode_samples(self.model, level, samples, assembly)]

        generated = draw(True)
        result = {"": decode(generated)}
        if level > 0 and getattr(Config, "GEN_ASSEMBLY", None) is not None and Config.STITCHER:
            result["_stitcher"] = decode(generated, "stitcher")
        if level > 0 and float(layer._level_setting("SAMPLE_CHILD_REFINE_BELOW_T", 0.0) or 0.0) > 0.0:
            result["_plain"] = decode(draw(False))
        return result

    def _distributed_generation(self, n):
        """Each rank draws n samples per level. Pool the texts before computing
        word rates so that a rank with fewer words has less weight."""
        world = self._world()
        rank = dist.get_rank() if world > 1 else 0
        levels = len(self.model.layers)
        first_seed = Config.SAMPLE_METRIC_SEED + rank * levels
        training = self.model.training
        try:
            self.model.eval()
            with _eager_stacks():
                local = [self._generation_texts(l, n, first_seed + l) for l in range(levels)]
        except Exception:
            # Even a failed sampler must join the collective. Never report a
            # partial set as if all the preselected seeds had been evaluated.
            import traceback
            traceback.print_exc()
            local = None
        finally:
            self.model.train(training)

        shards = [local]
        if world > 1:
            shards = [None] * world
            dist.all_gather_object(shards, local)
        if rank != 0:
            return None
        if any(shard is None for shard in shards):
            print("Skipping generation metrics because a rank failed to sample.")
            return None
        return [{key: [text for shard in shards for text in shard[l][key]]
                 for key in local[l]} for l in range(levels)]

    def _generation_metrics(self, level, n, out):
        self._score_generation(level, self._generation_texts(level, n), out)

    def _score_generation(self, level, draws, out):
        from utils.evaluation import word_stats
        vocab = self._word_list()
        labels = {"_stitcher": "with legacy stitcher assembly", "_plain": "without the child refinement"}
        for suffix, texts in draws.items():
            n = len(texts)
            prefix = f"gen_L{level}{suffix}"
            chars = sum(len(t) for t in texts) / n
            out[prefix + "_chars"] = chars
            if suffix:
                line = f"  {labels[suffix]}: mean length {chars:.1f} characters"
            else:
                print(texts[0][:100])
                line = f"  {n} samples of level {level}: mean length {chars:.1f} characters"
                if Config.SAMPLE_METRIC_ALL_RANKS:
                    out[prefix + "_draws"] = n
            if vocab is not None:
                rate, rate_long, words = word_stats(texts, vocab)
                if suffix != "_plain":
                    out[prefix + "_words_per_draw"] = words / n
                if words > 0:
                    out[prefix + "_word_rate"] = rate
                    out[prefix + "_word_rate_long"] = rate_long
                    line += f", real words {rate:.3f} (of 4 letters or more: {rate_long:.3f}), {words} words"
                    if not suffix:
                        line += f" ({words / n:.1f}/draw)"
            print(line)
            if not suffix:
                for text in texts[1:3]:
                    print("  " + text[:100])

    def _reconstruction_metrics(self, batch, leveled_compressed, n_docs, out):
        """Config.SAMPLE_METRIC_DOCS: the first n_docs documents of the batch rebuilt from all
        their codes of each level, every level decoding at t=0, against the text those codes own
        (utils.evaluation.document_char_accuracy). The mean per level goes into out."""
        from utils.evaluation import document_char_accuracy
        texts = batch["full_texts"]
        for level, layer in enumerate(self.model.layers):
            codes, spans = leveled_compressed[level], layer._last_packed_spans
            scores = []
            for d in range(min(n_docs, codes.shape[0])):
                units = int((codes[d].abs().sum(-1) > 0).sum().item())
                if units == 0:
                    continue
                first, last = int(spans[d, 0, 0].item()), int(spans[d, units - 1, 1].item())
                score = document_char_accuracy(self.model, level, codes[d, :units], texts[d, first:last])
                if score is not None:
                    scores.append(score)
            if scores:
                out[f"recon_L{level}_char_acc"] = sum(scores) / len(scores)
                print(f"{len(scores)} documents rebuilt from their level {level} codes: "
                      f"{out[f'recon_L{level}_char_acc']:.4f} of the characters right")

    def configure_optimizers(self):
        if Config.USE_MUON:
            # Muon is defined for 2-D hidden matrices. Conv1d kernels are 3-D and the
            # old ndim>=2 test accidentally treated them as batches of tiny matrices.
            # Output/routing heads also need AdamW rather than orthogonalized updates.
            # LEVEL_LR_SCALE and ENCODE_LR_SCALE partition parameters into scaled Muon/Adam
            # groups; when both are unset / 1.0 this produces the canonical two groups.
            _, _, group_specs = self._collect_muon_layout()
            param_groups = []
            neuron_norm = bool(getattr(Config, "MUON_NEURON_NORM", False))
            for params_list, use_muon, s, _ in group_specs:
                if use_muon:
                    param_groups.append(dict(params=params_list, lr=Config.MUON_LR * s,
                                            momentum=Config.MUON_MOMENTUM,
                                            weight_decay=float(getattr(Config, "MUON_WEIGHT_DECAY", 0.0)),
                                            use_muon=True))
                    if neuron_norm:   # NorMuon (the single-device optimizers know these keys)
                        param_groups[-1].update(neuron_norm=True,
                                                neuron_beta2=float(getattr(Config, "MUON_NEURON_BETA2", 0.95)))
                else:
                    param_groups.append(dict(params=params_list, lr=Config.LEARNING_RATE * s,
                                            eps=Config.EPS, use_muon=False))

            # Several GPUs: training_step averages the gradients over the ranks before the step
            # (_average_gradients), so every rank takes the same single-device step, NorMuon
            # included. muon.MuonWithAuxAdam, which splits the orthogonalization between ranks
            # and needs torch's own gradient synchronization, is not used.
            if getattr(Config, "FAST_OPTIMIZER", True):
                # Same update and state layout, batched (muon.py); checkpoints load either way.
                optimizer = FastSingleDeviceMuonWithAuxAdam(param_groups)
            else:
                optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
            # Muon's __init__ asserts exact group keys, so base_lr / level_lr_scale / is_encode
            # are attached after construction. The warmup schedule multiplies base_lr per group
            # instead of overwriting every group with the (Adam-scale) LEARNING_RATE.
            for group, (_, _, s, is_enc) in zip(optimizer.param_groups, group_specs):
                group["level_lr_scale"] = s
                group["is_encode"] = is_enc
                group["base_lr"] = (Config.MUON_LR if group.get("use_muon") else Config.LEARNING_RATE) * s
        else:
            # Use standard AdamW for all parameters (respecting LEVEL_LR_SCALE / ENCODE_LR_SCALE if set)
            scales = list(getattr(Config, "LEVEL_LR_SCALE", None) or [])
            per_level = any(float(s) != 1.0 for s in scales)
            raw_enc = getattr(Config, "ENCODE_LR_SCALE", None)
            if isinstance(raw_enc, (list, tuple)):
                per_encode = any(v is not None and float(v) != 1.0 for v in raw_enc)
                per_level = per_level or (per_encode and len({self._encode_scale_for_level(i) for i in range(len(self.model.layers))}) > 1)
            else:
                per_encode = raw_enc is not None and float(raw_enc) != 1.0
            if not (per_level or per_encode):
                params = [p for p in self.model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(params, lr=Config.LEARNING_RATE, eps=Config.EPS)
                for group in optimizer.param_groups:
                    group["level_lr_scale"] = 1.0
                    group["is_encode"] = False
                    group["base_lr"] = Config.LEARNING_RATE
            else:
                named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
                level_of = {
                    id(p): (int(n.split(".")[1]) if (n.startswith("layers.") or n.startswith("parent_time_tokens.")) else 0)
                    for n, p in named
                }
                encode_of = {id(p): self._is_encode_param(n) for n, p in named}
                lvl_buckets = sorted({level_of[id(p)] for _, p in named}) if per_level else [None]
                enc_buckets = [False, True] if per_encode else [None]
                adam_groups, meta = [], []
                for lvl in lvl_buckets:
                    lvl_s = float(scales[lvl]) if (per_level and lvl is not None and lvl < len(scales)) else 1.0
                    for enc_flag in enc_buckets:
                        enc_s = self._encode_scale_for_level(lvl) if enc_flag is True else 1.0
                        s = lvl_s * enc_s
                        ps = [
                            p for _, p in named
                            if (lvl is None or level_of[id(p)] == lvl)
                            and (enc_flag is None or encode_of[id(p)] == enc_flag)
                        ]
                        if ps:
                            adam_groups.append(dict(params=ps, lr=Config.LEARNING_RATE * s))
                            meta.append((s, bool(enc_flag)))
                optimizer = torch.optim.AdamW(adam_groups, lr=Config.LEARNING_RATE, eps=Config.EPS)
                for group, (s, is_enc) in zip(optimizer.param_groups, meta):
                    group["level_lr_scale"] = s
                    group["is_encode"] = is_enc
                    group["base_lr"] = Config.LEARNING_RATE * s

        return {"optimizer": optimizer}

class Zonkey(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_layer = nn.Embedding(Config.TOKENIZER_VOCAB_SIZE_CHARS, Config.TOKEN_EMBEDDING_SIZE)
        nn.init.normal_(self.token_embedding_layer.weight.data, mean=0.0, std=1.0)
        
        num_layers = Config.AGENT_LEVELS
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.layers.append(ZonkeyLayer(i,self.token_embedding_layer))
            else:
                self.layers.append(ZonkeyLayer(i,self.layers[i-1]))

        # Appended strictly AFTER self.layers so existing parameter indices stay unchanged and
        # no recursive aliases appear through previous_layer / stitcher submodules.
        if bool(getattr(Config, "PARENT_TIME_TOKEN", False)) and num_layers > 1:
            self.parent_time_tokens = nn.ParameterList([
                nn.Parameter(torch.zeros(Config.D_MODEL[i], device=Config.DEVICE), requires_grad=True)
                for i in range(num_layers - 1)
            ])
            for i in range(num_layers - 1):
                self.layers[i]._own_parent_time_token_ref = (self.parent_time_tokens[i],)
        else:
            self.parent_time_tokens = None



    def assemble(self, level, seq, existence_mask, is_real_inferred, mode=None):
        """Windows -> document (1, len, d).
        mode=None uses Config.STITCHER / Config.ASSEMBLY (rebuild default);
        mode='stitcher' forces the learned Stitcher; mode='align' forces existence-weighted
        1..L overlap alignment (including the full-window no-overlap cut c=L)."""
        layer = self.layers[level]
        if layer.k > 1:      # whole children: k tokens each, existence read at each child's start
            seq, is_real_inferred = layer.as_children(seq), is_real_inferred[:, ::layer.k]
            existence_mask = existence_mask[:, ::layer.k]
        if mode is None:
            use_stitcher = bool(getattr(Config, "STITCHER", True))
            asm_kind = getattr(Config, "ASSEMBLY", "align")
        elif mode == "stitcher":
            use_stitcher = True
            asm_kind = "align"
        else:
            use_stitcher = False
            asm_kind = mode
        if use_stitcher:
            doc, _, _ = layer.stitcher(seq, is_real_inferred, torch.tensor([seq.shape[0]], dtype=torch.long, device=seq.device))
            return self._clip_to_last_segment(doc, level, existence_mask)
        n, L = is_real_inferred.shape
        # The last window (never followed) is cut at its existence mask, as the stitcher does.
        last_len = existence_mask[-1].sum().clamp_min(1).long().view(1)
        if asm_kind == "align" and n > 1:
            # Cut window i after c in 1..L items (c = L is full window, zero overlap), scored by
            # log P(window i ends at c) plus right-existence-weighted normalized cosine overlap.
            e = is_real_inferred.clamp(1e-6, 1.0)
            drop = torch.cat([(e[:, :-1] - e[:, 1:]).clamp_min(1e-6), e[:, -1:]], dim=1)   # [n, L] for c = 1..L
            log_end = torch.log(drop[:-1])                                                  # [n-1, L]
            m = min(int(getattr(Config, "ASSEMBLY_MATCH_LEN", 4)), L)
            a = F.normalize(seq[:-1], dim=-1)                                               # [n-1, L, d]
            b = F.normalize(seq[1:, :m], dim=-1)                                            # [n-1, m, d]
            w_b = e[1:, :m]                                                                 # [n-1, m]
            num_sum = torch.zeros(n - 1, L, device=seq.device, dtype=seq.dtype)
            den_sum = torch.zeros(n - 1, L, device=seq.device, dtype=seq.dtype)
            for j in range(m):
                if L - 1 - j > 0:
                    sim = (a[:, 1 + j:] * b[:, j:j + 1]).sum(-1)                            # c in 1..L-1-j
                    wj = w_b[:, j:j + 1]
                    num_sum[:, :L - 1 - j] += wj * sim
                    den_sum[:, :L - 1 - j] += wj
            overlap_mean = torch.where(den_sum > 1e-6, num_sum / den_sum.clamp_min(2.0), torch.zeros_like(num_sum))
            beta_eff = float(getattr(Config, "ASSEMBLY_MATCH_WEIGHT", 2.0)) * m
            cut = (log_end + beta_eff * overlap_mean).argmax(-1) + 1                        # [n-1] in 1..L
            lengths = torch.cat([cut, last_len])
        else:
            # A position belongs to this window when its existence is above one half.
            lengths = torch.cat([(is_real_inferred[:-1] > float(getattr(Config, "ASSEMBLY_CUTOFF", 0.5))).sum(-1).clamp_min(1),
                                 last_len])
        keep = torch.arange(L, device=seq.device).unsqueeze(0) < lengths.unsqueeze(1)
        return seq[keep].unsqueeze(0)

    def _clip_to_last_segment(self, doc, level, existence_mask):
        """Trim a stitched document (1, max_doc_len, d) to its real content.

        The stitcher pastes every segment up to the next one's inferred start, and the last
        segment in full (all MAX_SEQ_LENGTHS positions), after which the buffer is zeros.
        Cut the last segment at its own existence length (existence_mask[-1]), which removes
        the untruncated tail ("        eeee") that ended most generated lines, and drops the
        zero rows so a lower level never decodes them."""
        starts = self.layers[level].stitcher.last_segment_start
        start = int(starts[0]) if len(starts) > 0 else 0
        last_len = max(1, int(existence_mask[-1].sum().item()))
        end = min(doc.shape[1], start + last_len)
        return doc[:, :end, :]

    def _clip_tail_by_existence(self, doc, level, existance_cutoff):
        max_seq_len = Config.MAX_SEQ_LENGTHS[level]
        doc_len = doc.shape[1]
        
        if doc_len <= max_seq_len:
            return doc
        
        tail_start = doc_len - max_seq_len
        tail_vectors = doc[:, tail_start:, :]
        
        bos_probs = self.layers[level].compute_bos_probability(tail_vectors)
        is_real_inferred = self.layers[level].bos_probs_to_inferred_real_position(bos_probs)
        
        existence_mask = (is_real_inferred > existance_cutoff).float()
        num_valid = existence_mask[0].sum().item()
        
        clip_length = tail_start + int(num_valid)
        return doc[:, :clip_length, :]
    
    def print_char_sequence(self,seq):
        generated_normalized = F.normalize(seq, dim=-1)
        embeddings_normalized = F.normalize(self.token_embedding_layer.weight, dim=-1)  # (vocab_size, d_model)
        logits = torch.matmul(generated_normalized, embeddings_normalized.t())
        logits = logits

        tokens_out = logits.argmax(dim=-1)
        print(self.token_ids_to_text(tokens_out))
        return 

    @staticmethod
    def token_ids_to_text(token_ids, encoding=None):
        """Decode byte/character token IDs back to text (raw UTF-8 by default, or legacy Latin-1
        when Config.TEXT_ENCODING == 'latin1'). 0 (PAD) and 1 (END) are dropped."""
        from data.wiki_chars import ids_to_text
        return ids_to_text(token_ids, encoding=encoding)
        
    def generate_sequence_from_level_N(
        self, N, num_diffusion_steps=0, fixed_compressed_vectors=None,
        noise_level=0.0, existance_cutoff=None, lower_diffusion_steps=0,
        lower_t=None, print_children=False, use_self_cond=None,
        from_parent_for_lower=None, assembly_mode=None,
    ):
        nl_val = float(noise_level.item()) if torch.is_tensor(noise_level) else float(noise_level)
        is_gen = (num_diffusion_steps is None) or (int(num_diffusion_steps) > 0) or (nl_val > 0.0) or (fixed_compressed_vectors is None)
        if from_parent_for_lower is None:
            from_parent_for_lower = is_gen
        if assembly_mode is None and is_gen:
            assembly_mode = getattr(Config, "GEN_ASSEMBLY", None)
        #get initial sequence, 
        initial_seq, existence_mask, is_real_inferred_final =  self.layers[N].generate(
            batch_size=1,
            num_diffusion_steps=num_diffusion_steps,
            fixed_compressed_vectors=fixed_compressed_vectors,
            noise_level=torch.tensor(noise_level, dtype=torch.float32, device=Config.DEVICE),
            existance_cutoff=existance_cutoff,
            use_self_cond=use_self_cond)
        if self.layers[N].k > 1:
            doc = self.assemble(N, initial_seq, existence_mask, is_real_inferred_final, mode=assembly_mode).squeeze(0)
        else:
            doc = initial_seq.squeeze(0)[0:existence_mask.bool().sum().item(),:] # <actual_len,d_model>
        if lower_t is None:
            # A completed parent denoise predicts clean child codes. Its structured
            # model error is not forward-diffusion noise with a known time label.
            lower_t = 0.0
        while N>0:
            N-=1
            seq, existence_mask, is_real_inferred = self.layers[N].generate(
                fixed_compressed_vectors=doc,
                noise_level=torch.full((doc.shape[0],), float(lower_t), dtype=torch.float32, device=Config.DEVICE),
                treat_as_noisy=True,
                num_diffusion_steps=lower_diffusion_steps, # zero here for no refinement by lower layers
                existance_cutoff=existance_cutoff,
                use_parent_time_token=bool(from_parent_for_lower),
                )
            if print_children and N == 0:
                for child_idx in range(min(3, seq.shape[0])):
                    child_len = int(existence_mask[child_idx].sum().item())
                    print(f"  child {child_idx}: ", end="")
                    self.print_char_sequence(seq[child_idx, :child_len])
            doc = self.assemble(N, seq, existence_mask, is_real_inferred, mode=assembly_mode).squeeze(0)
        self.print_char_sequence(doc[:100])
        return doc

    @torch.no_grad()
    def ar_generate_sequence_from_level_N(self, N, num_children=24, prompt=None, existance_cutoff=None,
                                          feedback="raw", max_chars=400):
        """Text from level N's AR pass (Config.AR_WEIGHT): continue `prompt` ([n, D] child codes
        of level N in document order; None starts a document) by num_children children
        (ZonkeyLayer.ar_generate), then decode the new children down to characters the ordinary
        way, every level at t=0. With num_children = 0 the prompt itself is decoded. Prints the
        text and returns the character vectors."""
        doc = self.layers[N].ar_generate(num_children, prompt=prompt, feedback=feedback) if num_children > 0 else prompt
        if doc is None or doc.shape[0] == 0:
            print("")
            return None
        level = N
        while level > 0:
            level -= 1
            seq, existence_mask, is_real_inferred = self.layers[level].generate(
                fixed_compressed_vectors=doc,
                noise_level=torch.zeros(doc.shape[0], dtype=torch.float32, device=Config.DEVICE),
                num_diffusion_steps=0,
                existance_cutoff=existance_cutoff
            )
            doc = self.assemble(level, seq, existence_mask, is_real_inferred).squeeze(0)
        self.print_char_sequence(doc[:max_chars])
        return doc

    def forward(self, batch):
        texts = batch["full_texts"]
        # The batch must be as wide as the configured document length. Until 2026-11-27 the
        # loader's worker processes cut documents at the DEFAULT length (data/wiki_chars.py),
        # and every three-level run trained on 1,024 characters with 2,048 configured.
        if texts.shape[1] != int(Config.MAX_DOC_LENGTHS[0]) and not getattr(self, "_warned_doc_length", False):
            self._warned_doc_length = True
            print(f"WARNING: batch holds {texts.shape[1]} characters per document, "
                  f"Config.MAX_DOC_LENGTHS[0] is {Config.MAX_DOC_LENGTHS[0]}")
        token_embeddings = self.token_embedding_layer(texts)
        is_real_position = (texts != 0)
        leveled_compressed = []
        leveled_losses = []

        # Content ids (utils/content_id.py): batches from the dataloader carry the prefix
        # hashes; synthetic batches (calibration, smoke tests) get them computed here.
        prefix_hash_b = batch.get("prefix_hash")
        if prefix_hash_b is None:
            prefix_hash_b = prefix_hash_tensor(texts)
        prefix_hash_b = prefix_hash_b.to(texts.device)
        pow_tab = getattr(self, "_pow_table_cache", None)
        if pow_tab is None or pow_tab.device != texts.device or pow_tab.shape[0] != Config.MAX_DOC_LENGTHS[0] + 1:
            pow_tab = pow_table(Config.MAX_DOC_LENGTHS[0], device=texts.device)
            self._pow_table_cache = pow_tab
        for layer in self.layers:
            layer._batch_prefix_hash = prefix_hash_b
            layer._pow_table = pow_tab
            layer._edit_bank = None
            layer._edit_source = None

        fake_negatives = None
        child_spans, child_ids = None, None
        for i in range(len(self.layers)):
            ctok = (self.parent_time_tokens[i - 1]
                    if (i > 0 and self.parent_time_tokens is not None and i - 1 < len(self.parent_time_tokens))
                    else None)
            if Config.USE_GRADIENT_CHECKPOINTING and getattr(Config, "GRADIENT_CHECKPOINT_SCOPE", "all") in ("all", "levels"):
                if i == 0:
                    denoised, is_real_inferred, compressed, losses, reconstructed_docs, is_real, fake_negatives, child_spans, child_ids = checkpoint(
                        self.layers[i], token_embeddings, is_real_position, texts, False, None, None, None, None, use_reentrant=False)
                else:
                    _, _, compressed, losses, _, is_real, fake_negatives, child_spans, child_ids = checkpoint(
                        self.layers[i], compressed, is_real.bool(), None, False, fake_negatives, child_spans, child_ids, ctok, use_reentrant=False)
            else:
                if i == 0:
                    denoised, is_real_inferred, compressed, losses, reconstructed_docs, is_real, fake_negatives, child_spans, child_ids = self.layers[i](
                        token_embeddings, is_real_position, token_ids=texts)
                else:
                    _, _, compressed, losses, _, is_real, fake_negatives, child_spans, child_ids = self.layers[i](
                        compressed, is_real.bool(), fake_negatives=fake_negatives,
                        child_spans=child_spans, child_ids=child_ids,
                        child_time_token=ctok)

            leveled_compressed.append(compressed)
            leveled_losses.append(losses)

        return leveled_compressed, leveled_losses
