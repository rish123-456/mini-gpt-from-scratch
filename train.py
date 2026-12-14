"""
Train the mini GPT.

    python train.py                                  # defaults: ~10M params, good on one GPU
    python train.py --preset cpu                     # small model that trains on a laptop CPU
    python train.py --n_layer 8 --n_embd 512 --max_iters 10000

Logs train/val loss to <out_dir>/log.csv and keeps the checkpoint with the best val loss.
"""

import argparse
import csv
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from minigpt.model import GPT, GPTConfig

PRESETS = {
    # roughly 0.8M non-embedding params; a few minutes on a laptop CPU
    "cpu": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, batch_size=32,
                max_iters=2000, eval_interval=200, eval_iters=20, lr=1e-3, dropout=0.1),
    # roughly 10M params; ~10-15 minutes on a single consumer GPU
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, batch_size=64,
                max_iters=5000, eval_interval=250, eval_iters=100, lr=6e-4, dropout=0.2),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="gpu")
    ap.add_argument("--data_dir", default="data/shakespeare")
    ap.add_argument("--out_dir", default="out")
    # model
    ap.add_argument("--n_layer", type=int)
    ap.add_argument("--n_head", type=int)
    ap.add_argument("--n_embd", type=int)
    ap.add_argument("--block_size", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--pos_emb", choices=["rope", "learned"], default="rope")
    ap.add_argument("--flash", action="store_true", help="use fused attention kernel")
    # training
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--max_iters", type=int)
    ap.add_argument("--eval_interval", type=int)
    ap.add_argument("--eval_iters", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup_iters", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    return args


def get_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(it: int, args) -> float:
    """Linear warmup, then cosine decay down to min_lr."""
    min_lr = args.lr * args.min_lr_ratio
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))) * (args.lr - min_lr)


@torch.no_grad()
def estimate_loss(model, splits, args, device, ctx):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.block_size, args.batch_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    cfg = GPTConfig(
        vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        pos_emb=args.pos_emb, use_flash=args.flash,
    )
    model = GPT(cfg).to(device)
    print(f"device: {device} | params: {model.num_params() / 1e6:.2f}M non-embedding, "
          f"{model.num_params(False) / 1e6:.2f}M total")

    optimizer = model.configure_optimizer(args.lr, args.weight_decay)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    train_model = torch.compile(model) if args.compile else model

    log_path = os.path.join(args.out_dir, "log.csv")
    log_f = open(log_path, "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s"])

    best_val = float("inf")
    t0 = time.time()
    splits = {"train": train_data, "val": val_data}
    for it in range(args.max_iters + 1):
        lr = lr_at(it, args)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss(model, splits, args, device, ctx)
            elapsed = time.time() - t0
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {elapsed:.0f}s")
            writer.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.6f}", f"{elapsed:.1f}"])
            log_f.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "iter": it,
                    "val_loss": best_val,
                    "args": vars(args),
                }, os.path.join(args.out_dir, "ckpt.pt"))
        if it == args.max_iters:
            break

        # gradient accumulation lets you simulate a bigger batch on a small GPU
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            with ctx:
                _, loss = train_model(x, y)
            scaler.scale(loss / args.grad_accum).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    log_f.close()
    print(f"done. best val loss {best_val:.4f} (perplexity {math.exp(best_val):.2f}). "
          f"checkpoint: {args.out_dir}/ckpt.pt")


if __name__ == "__main__":
    main()
