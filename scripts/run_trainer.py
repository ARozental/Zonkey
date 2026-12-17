import os
import sys
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helper_functions import start_tensorboard
import torch
import pytorch_lightning as pl
from pathlib import Path
import tensorboard as _tb  # ensure package present
from torch.utils.tensorboard import SummaryWriter
from configs.default_config import Config
from datetime import datetime
from utils.helper_functions import make_trainer_config, make_tb_writer
import json

from models.zonkey import PlZonkey
from models.transformer import open_new_attention_gates
from data.wiki_chars import create_dataloader


def run_training(args):
    # Several GPUs (Config.NUM_GPUS): Lightning starts this script once more per extra GPU, with
    # LOCAL_RANK set, when rank 0 reaches trainer.fit. What the ranks must agree on is handed
    # down through the environment, which those processes inherit.
    num_gpus = max(1, int(getattr(Config, "NUM_GPUS", 1) or 1))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if num_gpus > 1 and Config.DEVICE == "cuda" and torch.cuda.is_available():
        # "cuda" (Config.DEVICE, used all over the model) then means this rank's own GPU.
        torch.cuda.set_device(local_rank)
    # One run id for every rank (the checkpoint and TensorBoard directory name).
    run_id = os.environ.setdefault("ZONKEY_RUN_ID", datetime.now().strftime("%Y%m%d-%H%M%S"))
    time_now = datetime.strptime(run_id, "%Y%m%d-%H%M%S")
    # One document order for every rank (ZONKEY_DATA_SEED; drawn when unset). A run that restores
    # a checkpoint's trainer state continues that order at the checkpoint's position (see
    # data.wiki_chars.resume_data_position); every other start reads a new order from its beginning.
    data_seed = os.environ.get("ZONKEY_DATA_SEED")
    data_seed = int(data_seed) if data_seed is not None else None
    resume_data = None

    # Initialize TensorBoard writer (rank 0 only)
    tb_writer = make_tb_writer(time_now) if local_rank == 0 else None

    # Model init or resume from checkpoint if provided
    ckpt_path = None
    resume_trainer_state = False
    if args.resume:
        resumed_path = os.environ.get("ZONKEY_MIGRATED_RESUME_CKPT") or args.resume
        ckpt_path = Path(resumed_path).expanduser()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        ckpt_enc = checkpoint.get("text_encoding", "latin1")
        if str(getattr(Config, "TEXT_ENCODING", "latin1")).lower() != str(ckpt_enc).lower():
            print(f"WARNING: Config.TEXT_ENCODING is {Config.TEXT_ENCODING!r} while checkpoint recorded {ckpt_enc!r}")
        optimizer_states = checkpoint.get("optimizer_states", [])
        checkpoint_had_muon = any(
            group.get("use_muon", False)
            for state in optimizer_states
            for group in state.get("param_groups", [])
        )
        optimizer_compatible = (
            checkpoint.get("optimizer_layout_version", 1) == 2
            and checkpoint_had_muon == Config.USE_MUON
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        model = PlZonkey(writer=tb_writer)
        # A full (optimizer-state) resume needs the exact same parameters and a loadable or
        # remappable optimizer group layout; if the ONLY difference is newly enabled zero-init
        # parent_time_tokens, losslessly migrate the checkpoint once so all ranks preserve 100%
        # of NorMuon, AdamW, EMA, and trainer state.
        model_keys = set(model.state_dict().keys())
        own_state = model.state_dict()
        same_params = (set(state_dict.keys()) == model_keys
                       and all(tuple(state_dict[k].shape) == tuple(own_state[k].shape) for k in model_keys))
        if not same_params and optimizer_compatible and model.can_migrate_parent_time_tokens(checkpoint):
            import time as _time
            migrated_path = ckpt_path.parent / f"{ckpt_path.stem}.parent_tok_migrated.ckpt"
            if local_rank == 0:
                model.migrate_checkpoint_for_parent_time_tokens(checkpoint)
                tmp_mig = ckpt_path.parent / f".{ckpt_path.stem}.parent_tok_migrated.tmp.{os.getpid()}"
                torch.save(checkpoint, str(tmp_mig))
                os.replace(str(tmp_mig), str(migrated_path))
                os.environ["ZONKEY_MIGRATED_RESUME_CKPT"] = str(migrated_path)
                print(f"Migrated {ckpt_path.name} -> {migrated_path.name} with zero-init parent_time_tokens "
                      f"(100% optimizer + EMA + trainer state preserved)")
            else:
                for _ in range(600):
                    if migrated_path.exists():
                        break
                    _time.sleep(0.1)
                checkpoint = torch.load(str(migrated_path), map_location="cpu", weights_only=False)
            ckpt_path = migrated_path
            state_dict = checkpoint.get("state_dict", checkpoint)
            optimizer_states = checkpoint.get("optimizer_states", [])
            same_params = (set(state_dict.keys()) == model_keys
                           and all(tuple(state_dict[k].shape) == tuple(own_state[k].shape) for k in model_keys))
        if optimizer_compatible and same_params:
            optimizer_compatible = model.can_load_or_remap_optimizer_state(optimizer_states)
        weights_only = getattr(args, 'load_weights_only', False) or not optimizer_compatible or not same_params
        if weights_only:
            # Only tensors whose name AND shape match are loaded; everything else keeps its init.
            loadable = {k: v for k, v in state_dict.items() if k in own_state and tuple(v.shape) == tuple(own_state[k].shape)}
            skipped = sorted(k for k in state_dict if k in own_state and k not in loadable)
            incompatible = model.load_state_dict(loadable, strict=False)
            # A gate the checkpoint's layer did not have starts open, not random.
            opened = open_new_attention_gates(model, incompatible.missing_keys, loadable.keys())
            if opened:
                print(f"Attention gates new to loaded layers, started open: {opened} tensors")
            if checkpoint.get("ema_state") is not None and model.use_ema:
                model.load_ema_state(checkpoint["ema_state"])
            if model.use_ema and model.extra_ema_decays:
                model.load_extra_ema_states(checkpoint.get("extra_ema_states"), fallback_ema=model._ema)
            # Lightning restarts global_step at 0 on a weights-only resume: continue the LR
            # schedule (and TensorBoard steps) from where the checkpoint stopped.
            if not int(getattr(Config, "LR_SCHEDULE_OFFSET", 0) or 0):
                model._schedule_offset = int(checkpoint.get("schedule_step", checkpoint.get("global_step", 0)) or 0)
            if getattr(args, 'load_weights_only', False):
                reason = "requested"
            elif not optimizer_compatible:
                reason = "optimizer layout changed"
            else:
                reason = "parameters changed"
            print(f"Loaded checkpoint weights with strict=False ({reason}); optimizer starts fresh; "
                  f"LR schedule continues at step {model._schedule_offset}")
            missing = [k for k in incompatible.missing_keys if k not in skipped]
            if missing:
                print(f"Missing keys (new params kept random): {len(missing)}")
            if skipped:
                print(f"Shape-changed keys (kept random): {len(skipped)}")
            if incompatible.unexpected_keys:
                print(f"Unexpected keys (ignored): {len(incompatible.unexpected_keys)}")
            ckpt_path = None
        else:
            del model
            model = PlZonkey.load_from_checkpoint(str(ckpt_path), writer=tb_writer)
            resume_trainer_state = True
            if Config.USE_OPTIMIZER_CHECKPOINT:     # the trainer state is restored below: so is the data position
                fit_state = (checkpoint.get("loops") or {}).get("fit_loop") or {}
                resume_data = {"epoch": checkpoint.get("epoch"), "global_step": checkpoint.get("global_step"),
                               "data_state": checkpoint.get("data_state"),
                               "loops": {"fit_loop": {"epoch_loop.batch_progress": fit_state.get("epoch_loop.batch_progress")}}}
        del checkpoint
    else:
        model = PlZonkey(writer=tb_writer)

    # Optional: run memory calibration before training
    if getattr(args, 'calibrate', False) and local_rank == 0:
        fits = model.calibrate_memory()
        if not fits:
            print("Aborting: worst-case batch does not fit in GPU memory.")
            return

    # Data & Trainer
    dataloader = create_dataloader(batch_size=Config.BATCH_SIZE, num_workers=Config.NUM_WORKERS,
                                   world_size=num_gpus, rank=local_rank, seed=data_seed, resume=resume_data)
    # The other ranks start at trainer.fit and inherit the environment: they read the same order.
    # The model keeps the sampler so that its checkpoints record the order and the position.
    model._data_sampler = dataloader.sampler if hasattr(dataloader.sampler, "state") else None
    if model._data_sampler is not None:
        os.environ["ZONKEY_DATA_SEED"] = str(model._data_sampler.seed)
    trainer = pl.Trainer(**make_trainer_config(time_now))
    
    # Pass ckpt_path to trainer.fit() to restore trainer state (global_step, epoch, etc.)
    if ckpt_path and resume_trainer_state and Config.USE_OPTIMIZER_CHECKPOINT:
        trainer.fit(model, dataloader, ckpt_path=str(ckpt_path))
    else:
        trainer.fit(model, dataloader)

    # Close the writer to flush remaining events
    if model.tb_writer is not None:
        model.tb_writer.close()
