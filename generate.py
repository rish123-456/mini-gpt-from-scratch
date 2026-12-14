"""
Generate text from a trained checkpoint.

    python generate.py --prompt "ROMEO:" --max_new_tokens 300 --temperature 0.8 --top_k 50
"""

import argparse
import os

import torch

from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--data_dir", default="data/shakespeare", help="folder with tokenizer.json")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--no_cache", action="store_true", help="disable the KV cache")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = GPT(GPTConfig(**ckpt["config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    tok = load_tokenizer(os.path.join(args.data_dir, "tokenizer.json"))

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=args.device)
    for i in range(args.num_samples):
        out = model.generate(idx, args.max_new_tokens, temperature=args.temperature,
                             top_k=args.top_k, top_p=args.top_p, use_cache=not args.no_cache)
        print(f"----- sample {i + 1} -----")
        print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
