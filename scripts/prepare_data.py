"""
Download a text corpus, train a tokenizer on it, and write train/val token files.

    python scripts/prepare_data.py                       # Tiny Shakespeare + BPE (vocab 512)
    python scripts/prepare_data.py --tokenizer char
    python scripts/prepare_data.py --input my_text.txt --vocab_size 1024
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minigpt.tokenizer import BPETokenizer, CharTokenizer  # noqa: E402

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="path to a .txt file (default: download Tiny Shakespeare)")
    ap.add_argument("--out_dir", default="data/shakespeare")
    ap.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe")
    ap.add_argument("--vocab_size", type=int, default=512)
    ap.add_argument("--val_frac", type=float, default=0.1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            text = f.read()
    else:
        raw_path = os.path.join(args.out_dir, "input.txt")
        if not os.path.exists(raw_path):
            print(f"downloading {SHAKESPEARE_URL}")
            urllib.request.urlretrieve(SHAKESPEARE_URL, raw_path)
        with open(raw_path, encoding="utf-8") as f:
            text = f.read()
    print(f"corpus: {len(text):,} characters")

    # train the tokenizer on the training split only, so validation stays unseen
    split = int(len(text) * (1 - args.val_frac))
    train_text, val_text = text[:split], text[split:]

    t0 = time.time()
    if args.tokenizer == "char":
        tok = CharTokenizer().train(text)  # must cover every character in val too
    else:
        tok = BPETokenizer().train(train_text, args.vocab_size, verbose=True)
    print(f"tokenizer: {args.tokenizer}, vocab {tok.vocab_size}, trained in {time.time() - t0:.1f}s")

    train_ids = np.array(tok.encode(train_text), dtype=np.uint16)
    val_ids = np.array(tok.encode(val_text), dtype=np.uint16)
    train_ids.tofile(os.path.join(args.out_dir, "train.bin"))
    val_ids.tofile(os.path.join(args.out_dir, "val.bin"))
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": tok.vocab_size,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "chars_per_token": round(len(train_text) / len(train_ids), 3),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
