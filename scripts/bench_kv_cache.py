"""
Measure how much the KV cache speeds up generation.

    python scripts/bench_kv_cache.py --device cpu
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minigpt.model import GPT, GPTConfig  # noqa: E402


def bench(model, idx, n_tokens, use_cache, repeats=3):
    times = []
    for _ in range(repeats):
        torch.manual_seed(0)
        t0 = time.perf_counter()
        model.generate(idx, n_tokens, temperature=1.0, use_cache=use_cache)
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--tokens", type=int, nargs="+", default=[64, 128, 256, 448])
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    cfg = GPTConfig(vocab_size=512, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=0.0)
    model = GPT(cfg).to(args.device).eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=args.device)
    print(f"model: {model.num_params() / 1e6:.1f}M params, device {args.device}")
    print(f"{'new tokens':>10} | {'no cache (s)':>12} | {'KV cache (s)':>12} | speed-up")
    for n in args.tokens:
        t_no = bench(model, idx, n, use_cache=False)
        t_kv = bench(model, idx, n, use_cache=True)
        print(f"{n:>10} | {t_no:>12.3f} | {t_kv:>12.3f} | {t_no / t_kv:.2f}x")


if __name__ == "__main__":
    main()
