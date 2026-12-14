"""Plot train/val loss from out/log.csv into docs/loss_curve.png."""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="out/log.csv")
    ap.add_argument("--out", default="docs/loss_curve.png")
    args = ap.parse_args()

    its, tr, va = [], [], []
    with open(args.log) as f:
        for row in csv.DictReader(f):
            its.append(int(row["iter"]))
            tr.append(float(row["train_loss"]))
            va.append(float(row["val_loss"]))

    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot(its, tr, label="train", linewidth=2)
    ax.plot(its, va, label="validation", linewidth=2)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Mini GPT training on Tiny Shakespeare")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
