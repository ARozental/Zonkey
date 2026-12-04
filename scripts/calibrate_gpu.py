"""Measure, on ONE GPU, what a per-GPU batch costs: worst-case memory and seconds per training step,
for several batch sizes and with gradient checkpointing on and off. The numbers decide BATCH_SIZE,
MAX_SEQUENCES_PER_BATCH and USE_GRADIENT_CHECKPOINTING of a config for several GPUs (Config.NUM_GPUS:
both are per GPU there).

    python scripts/calibrate_gpu.py --param_file configs/overhaul_l3_stacked_ar.json \
        --batch 8 15 30 --checkpointing on off --checkpoint <a trained .ckpt> --gpus 8

Every setting runs in its own process (clean memory, its own compilation). The window caps are
scaled with the batch from the config's own (caps * batch / BATCH_SIZE).

- memory: the trainer's worst case (every Splitter forced to its cap, full-length documents).
- time: forward, backward and optimizer step on real documents, the median over the steps after
  the warm-up. With --checkpoint the Splitters cut as in training, so the step is the size it has
  in a run; without one an untrained model cuts about half as often and the step is too fast.
- the last columns project a run on --gpus GPUs: steps and documents per hour, before the cost of
  averaging the gradients between them (one all_reduce of all gradients per step).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _one(spec):
    """One setting, in this process. Prints a line starting with RESULT and a JSON object."""
    import torch
    torch.set_float32_matmul_precision("high")
    from configs.default_config import Config
    names = {n for n in dir(Config) if n.isupper()}
    cfg = json.load(open(spec["param_file"]))
    for k, v in cfg.items():
        K = k if k in names else k.upper()
        if K in names:
            setattr(Config, K, v)
    base_batch = int(Config.BATCH_SIZE)
    Config.NUM_GPUS = 1
    Config.BATCH_SIZE = int(spec["batch"])
    Config.MAX_SEQUENCES_PER_BATCH = [max(1, int(round(c * spec["batch"] / base_batch))) for c in Config.MAX_SEQUENCES_PER_BATCH]
    Config.USE_GRADIENT_CHECKPOINTING = bool(spec["checkpointing"])
    for k, v in (spec.get("set") or {}).items():
        setattr(Config, k, v)
    cuda = Config.DEVICE == "cuda" and torch.cuda.is_available()

    from models.zonkey import PlZonkey, aggregate_leveled_losses
    module = PlZonkey()
    if spec.get("checkpoint"):
        state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
        own = module.state_dict()
        res = module.load_state_dict({k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}, strict=False)
        trained = len([k for k in res.missing_keys if k in dict(module.named_parameters())]) == 0
        del state
    else:
        trained = False
    out = dict(batch=Config.BATCH_SIZE, caps=Config.MAX_SEQUENCES_PER_BATCH, checkpointing=Config.USE_GRADIENT_CHECKPOINTING,
               trained=trained, fits=None, peak_allocated_gb=None, peak_reserved_gb=None, step_seconds=None)

    if cuda:
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        out["fits"] = bool(module.calibrate_memory(num_gpus=int(spec.get("gpus", 1))))
        out["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        out["est_rank0_gb"] = getattr(module, "_last_calibrate_est_rank0_gb", None)
        out["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        if not out["fits"]:
            print("RESULT " + json.dumps(out)); return
    module.to(Config.DEVICE)
    module.train()

    # Real documents, as the training reads them (falls back to random characters without the dataset).
    steps = int(spec["steps"])
    try:
        from data.wiki_chars import create_dataloader
        loader = iter(create_dataloader(batch_size=Config.BATCH_SIZE, num_workers=0, max_examples=4096))
        batches = [next(loader)["full_texts"] for _ in range(steps)]
        out["text"] = "wikipedia"
    except Exception as e:                                             # noqa: BLE001
        batches = [torch.randint(3, 120, (Config.BATCH_SIZE, Config.MAX_DOC_LENGTHS[0])) for _ in range(steps)]
        out["text"] = "random characters (%s)" % type(e).__name__
    optimizer = module.configure_optimizers()["optimizer"]
    Config.RATE_PRICE_SCALE = 1.0
    Config.AR_SCALE = 1.0
    times, windows = [], []
    for texts in batches:
        if cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        _, losses = module.model.forward({"full_texts": texts.to(Config.DEVICE)})
        total, _ = aggregate_leveled_losses(losses)
        total.backward()
        for layer in module.model.layers:
            layer.push_clean_to_queue()
        if Config.GRAD_CLIP_VAL > 0:
            torch.nn.utils.clip_grad_norm_([p for p in module.model.parameters() if p.requires_grad], Config.GRAD_CLIP_VAL)
        optimizer.step()
        optimizer.zero_grad()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        rates = []
        for d in losses:
            v = d.get("avg_bos_prob")
            v = getattr(v, "tensor", v)
            rates.append(round(float(v.detach().float().mean()), 3) if v is not None else None)
        windows.append(rates)
        del losses, total
    warm = min(len(times) - 1, int(spec["warmup"]))
    out["step_seconds"] = round(statistics.median(times[warm:]), 3)
    out["first_step_seconds"] = round(times[0], 1)
    out["boundary_rates"] = windows[-1]
    if cuda:
        out["peak_allocated_training_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    print("RESULT " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param_file", required=True)
    ap.add_argument("--batch", type=int, nargs="+", required=True, help="documents per GPU to try")
    ap.add_argument("--checkpointing", nargs="+", default=["on", "off"], choices=["on", "off"])
    ap.add_argument("--checkpoint", default=None, help="a trained checkpoint, for realistic boundary rates")
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--warmup", type=int, default=4, help="steps left out of the median (compilation)")
    ap.add_argument("--gpus", type=int, default=8, help="project a run on this many GPUs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON", help="more Config overrides, e.g. MAX_DOC_LENGTHS=[4096,608,256,96]")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        _one(json.loads(args.one)); return

    extra = {}
    for item in args.set:
        k, v = item.split("=", 1)
        extra[k] = json.loads(v)
    rows = []
    for ck in args.checkpointing:
        for b in args.batch:
            spec = dict(param_file=args.param_file, batch=b, checkpointing=(ck == "on"), checkpoint=args.checkpoint,
                        steps=args.steps, warmup=args.warmup, gpus=args.gpus, set=extra)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--param_file", args.param_file, "--batch", str(b),
                                "--one", json.dumps(spec)], capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                oom = "out of memory" in (p.stdout + p.stderr).lower()
                rows.append(dict(batch=b, checkpointing=(ck == "on"), error="out of memory" if oom else (p.stderr.strip().splitlines() or ["failed"])[-1][:120]))
            else:
                rows.append(json.loads(line[0][len("RESULT "):]))
            print(rows[-1], flush=True)

    print("\n%-6s %-14s %-22s %-11s %-11s %-10s %-12s | on %d GPUs: %-11s %s" % (
        "batch", "checkpointing", "caps", "worst GB", "reserved", "s/step", "docs/s", args.gpus, "steps/hour", "documents/hour"))
    for r in rows:
        if r.get("error") or not r.get("step_seconds"):
            print("%-6s %-14s %s" % (r["batch"], "on" if r["checkpointing"] else "off", r.get("error") or ("does not fit: worst case %s GB" % r.get("peak_allocated_gb"))))
            continue
        s = r["step_seconds"]
        print("%-6d %-14s %-22s %-11s %-11s %-10.2f %-12.1f | %-22d %d" % (
            r["batch"], "on" if r["checkpointing"] else "off", str(r["caps"]), r.get("peak_allocated_gb"), r.get("peak_reserved_gb"),
            s, r["batch"] / s, round(3600 / s), round(3600 / s * r["batch"] * args.gpus)))
    if rows and not rows[0].get("trained", False):
        print("\nNo trained checkpoint was loaded: an untrained Splitter cuts about half as often, so these steps are faster than a run's.")


if __name__ == "__main__":
    main()
