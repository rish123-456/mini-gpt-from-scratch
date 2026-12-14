# 🧠 Mini GPT from scratch

A GPT-style language model written from scratch in PyTorch: **tokenizer, attention, RoPE, KV cache,
training loop and sampling**, with no `nn.MultiheadAttention`, no Hugging Face, and no copied
model code. Every component is small enough to read in one sitting and is covered by tests that
check the *properties* that make it correct (causality, cache equivalence, relative positions).

```mermaid
flowchart LR
    T[Text] --> BPE[Byte-level BPE<br/>tokenizer] --> E[Token embedding]
    E --> B1[Block 1] --> B2[...] --> BN[Block N] --> LN[LayerNorm] --> H[LM head<br/>tied weights] --> S[Sampling<br/>temp / top-k / top-p]
    subgraph Block [Transformer block, pre-LN]
      direction TB
      A1[LayerNorm] --> A2[Causal multi-head attention<br/>+ RoPE + KV cache] --> A3[+ residual]
      A3 --> M1[LayerNorm] --> M2[MLP 4x, GELU] --> M3[+ residual]
    end
```

## What's implemented

| Component | File | Details |
|---|---|---|
| **Byte-level BPE tokenizer** | `minigpt/tokenizer.py` | Trains merges from raw bytes (GPT-2 idea), regex pre-splitting, never produces an unknown token |
| Character tokenizer | `minigpt/tokenizer.py` | Baseline for comparison |
| **Causal self-attention** | `minigpt/model.py` | `softmax(QKᵀ/√d + mask)·V` written out by hand; optional fused kernel (`--flash`) |
| **Rotary position embeddings** | `minigpt/model.py` | Rotates query/key channel pairs by position, so `q·k` depends only on relative distance |
| Learned position embeddings | `minigpt/model.py` | GPT-2 style, switchable with `--pos_emb learned` |
| **KV cache** | `minigpt/model.py` | Stores past keys/values so each new token costs one forward step, not a full re-run |
| Pre-LN blocks, GELU MLP | `minigpt/model.py` | Residual-projection init scaled by `1/√(2·n_layer)` (GPT-2) |
| Weight tying | `minigpt/model.py` | Input embedding and output head share one matrix |
| **Training loop** | `train.py` | AdamW (decay only on matrices), warmup + cosine LR, gradient clipping, gradient accumulation, mixed precision on GPU, best-checkpoint saving |
| **Sampling** | `minigpt/model.py` | Greedy, temperature, top-k, top-p (nucleus) |

## Results (measured)

**Training run.** Tiny Shakespeare (1.1M characters), BPE with vocab 512 (≈1.94 characters per token),
`--preset cpu`: 4 layers, 4 heads, 128-dim, context 128, **0.85M parameters**. 2,000 iterations took
**~10 minutes on a 2-core CPU**:

| | value |
|---|---|
| initial loss | 6.25 (≈ ln 512, i.e. a uniform guess) |
| best validation loss | **2.82** (perplexity 16.8) |
| final train loss | 2.50 |

![loss curve](docs/loss_curve.png)

Sample from this tiny CPU model (`python generate.py --prompt "ROMEO:" --temperature 0.8 --top_k 50`):

```
ROMEO:
This tell me; I cannot go, thou never pray;
He want to him, and worthy motion,
And impluck and swearing, which I be sin?

Messenger:
Now, in business, I have so leaved.

PAULINA:
Be citizens him.
```

It has learned the play format, speaker names, line lengths and iambic-ish rhythm, but not meaning,
which is expected at 0.85M parameters. The `--preset gpu` config (6 layers, 384-dim, ~10M parameters)
is the next step on a GPU (or a free Colab T4).

**KV cache speed-up.** `python scripts/bench_kv_cache.py` (6 layers, 384-dim, CPU, best of 3 runs):

| new tokens | no cache | KV cache | speed-up |
|---|---|---|---|
| 64 | 0.442 s | 0.167 s | **2.6x** |
| 128 | 1.300 s | 0.335 s | **3.9x** |
| 256 | 4.534 s | 0.743 s | **6.1x** |

The gap grows with length: without a cache, step *t* re-processes all *t* previous tokens
(O(n²) total work for n tokens); with a cache each step processes one token, and the total grows roughly linearly.

## Quickstart

```bash
git clone https://github.com/rish123-456/mini-gpt-from-scratch && cd mini-gpt-from-scratch
pip install -r requirements.txt

python scripts/prepare_data.py                 # download Tiny Shakespeare, train BPE, write token files
python train.py --preset cpu                   # ~10 min on a laptop CPU
python train.py --preset gpu                   # ~10M params, on a GPU
python generate.py --prompt "ROMEO:" --top_k 50
python scripts/plot_loss.py                    # docs/loss_curve.png
python scripts/bench_kv_cache.py               # cache vs no cache
python -m pytest -q                            # 18 tests
```

Train on your own text: `python scripts/prepare_data.py --input my_text.txt --out_dir data/mine`.

## Tests that prove correctness

| Test | What it checks |
|---|---|
| `test_causality` | Changing token *t* never changes the outputs at positions < *t* (the mask works) |
| `test_kv_cache_matches_full_forward` | Token-by-token decoding with the cache gives the **same logits** as one full pass (RoPE and learned positions, manual and fused attention) |
| `test_generate_with_and_without_cache_is_identical` | Same seed → same text, including when generation runs past the context length |
| `test_rope_preserves_norm_and_is_relative` | Rotation keeps vector length; `q·k` at positions (3, 7) equals (20, 24) |
| `test_can_overfit_one_batch` | The full training path can memorise a batch (loss < 0.1) |
| `test_output_shapes_and_loss` | An untrained model's loss is ≈ ln(vocab), i.e. it starts out guessing uniformly |
| tokenizer tests | Round-trip on any Unicode text, compression, frequent words become single tokens |

## Interview notes

<details><summary>Why divide by √d in attention?</summary>
If q and k have unit-variance components, q·k has variance d. Large logits push softmax into a
near one-hot regime where gradients vanish. Dividing by √d keeps the variance around 1.
</details>

<details><summary>Why multiple heads?</summary>
Each head has its own Q/K/V projections, so different heads can attend to different things (previous
token, matching bracket, subject of the sentence) in parallel. The cost is the same as one big head,
because the model dimension is split between heads.
</details>

<details><summary>Pre-LN vs post-LN?</summary>
Pre-LN (normalise before attention/MLP, add the residual after) keeps a clean residual path from input
to output, so gradients flow well. Deep transformers train stably without careful warmup tricks. Post-LN (the
original 2017 transformer) is harder to train deep.
</details>

<details><summary>How does RoPE work, and why is it used instead of learned positions?</summary>
Each pair of channels in q and k is rotated by an angle proportional to the position. The dot product of
two rotated vectors depends only on the *difference* of their angles, so attention scores encode
relative position directly. There are no position parameters, and it extends to longer contexts more gracefully.
Used in LLaMA, Mistral, Qwen.
</details>

<details><summary>What does the KV cache store, and what does it cost?</summary>
For each layer, the keys and values of all previous tokens. Memory = 2 × layers × heads × head_dim × seq_len
× batch × bytes per value. For large models this, not the weights, limits batch size and context length. That is
why GQA/MQA (sharing K/V between heads) and paged attention exist.
</details>

<details><summary>Why BPE instead of characters or words?</summary>
Characters make sequences long (attention is O(n²)); whole words give a huge vocabulary and unknown words. BPE
sits between them: frequent words become single tokens, rare words are split into pieces, and byte-level BPE
can encode any string.
</details>

<details><summary>Temperature vs top-k vs top-p?</summary>
Temperature rescales logits (sharper or flatter distribution). Top-k keeps the k most likely tokens. Top-p keeps
the smallest set whose probability adds up to p, so the candidate count adapts: few candidates when the model is sure,
many when it is not.
</details>

<details><summary>Why weight tying?</summary>
The embedding maps token → vector and the output head maps vector → token scores; sharing them saves
vocab × d parameters and usually improves perplexity on small models.
</details>

## Project structure

```
minigpt/model.py         GPT, attention, RoPE, KV cache, sampling
minigpt/tokenizer.py     byte-level BPE + char tokenizer
train.py                 training loop
generate.py              text generation
scripts/prepare_data.py  download + tokenise a corpus
scripts/bench_kv_cache.py
scripts/plot_loss.py
tests/                   18 tests
```

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE, 2016)
- Andrej Karpathy's *Zero to Hero* lectures, a great companion for understanding these ideas

## License

MIT
