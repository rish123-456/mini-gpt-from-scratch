import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minigpt.model import GPT, GPTConfig, KVCache, apply_rope, precompute_rope  # noqa: E402


def tiny(pos_emb="rope", **kw):
    cfg = GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_embd=32,
                    dropout=0.0, pos_emb=pos_emb, **kw)
    torch.manual_seed(0)
    return GPT(cfg).eval()


@pytest.mark.parametrize("pos_emb", ["rope", "learned"])
def test_output_shapes_and_loss(pos_emb):
    model = tiny(pos_emb)
    x = torch.randint(0, 50, (3, 16))
    y = torch.randint(0, 50, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, 50)
    # an untrained model should be close to uniform: loss ~ ln(vocab)
    assert abs(loss.item() - torch.log(torch.tensor(50.0)).item()) < 0.3


@pytest.mark.parametrize("pos_emb", ["rope", "learned"])
def test_causality(pos_emb):
    """Changing a future token must not change the predictions for earlier positions."""
    model = tiny(pos_emb)
    x = torch.randint(0, 50, (1, 20))
    x2 = x.clone()
    x2[0, 12] = (x2[0, 12] + 1) % 50
    a, _ = model(x)
    b, _ = model(x2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5)
    assert not torch.allclose(a[:, 12:], b[:, 12:], atol=1e-5)


@pytest.mark.parametrize("pos_emb", ["rope", "learned"])
@pytest.mark.parametrize("flash", [False, True])
def test_kv_cache_matches_full_forward(pos_emb, flash):
    """Token-by-token decoding with a cache must give the same logits as one full pass."""
    model = tiny(pos_emb, use_flash=flash)
    x = torch.randint(0, 50, (2, 24))
    full, _ = model(x)

    caches = [KVCache() for _ in model.blocks]
    prefix, _ = model(x[:, :10], caches=caches)     # prefill
    step_logits = [prefix]
    for t in range(10, 24):
        out, _ = model(x[:, t:t + 1], caches=caches)
        step_logits.append(out)
    cached = torch.cat(step_logits, dim=1)
    assert torch.allclose(full, cached, atol=1e-5)


def test_generate_with_and_without_cache_is_identical():
    model = tiny("rope")
    idx = torch.randint(0, 50, (1, 5))
    torch.manual_seed(123)
    a = model.generate(idx, 40, temperature=1.0, use_cache=True)   # goes past block_size
    torch.manual_seed(123)
    b = model.generate(idx, 40, temperature=1.0, use_cache=False)
    assert torch.equal(a, b)
    assert a.shape == (1, 45)


def test_rope_preserves_norm_and_is_relative():
    cos, sin = precompute_rope(8, 64)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)
    # rotation does not change vector length
    assert torch.allclose(apply_rope(q, cos, sin, 5).norm(), q.norm(), atol=1e-5)
    # q·k depends only on the distance between positions: (3, 7) and (20, 24) both have distance 4
    d1 = (apply_rope(q, cos, sin, 3) * apply_rope(k, cos, sin, 7)).sum()
    d2 = (apply_rope(q, cos, sin, 20) * apply_rope(k, cos, sin, 24)).sum()
    assert torch.allclose(d1, d2, atol=1e-4)


def test_sampling_filters():
    logits = torch.tensor([[5.0, 4.0, 1.0, -2.0]])
    # greedy
    assert GPT.sample_next(logits, temperature=0).item() == 0
    # top-k = 2 never picks tokens 2 or 3
    torch.manual_seed(0)
    picks = {GPT.sample_next(logits, top_k=2).item() for _ in range(200)}
    assert picks <= {0, 1}
    # top-p small enough keeps only the top token
    picks = {GPT.sample_next(logits, top_p=0.5).item() for _ in range(200)}
    assert picks == {0}


def test_weight_tying():
    model = tiny()
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_can_overfit_one_batch():
    """Sanity check of the whole training path: memorise a single batch."""
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(cfg)
    opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0)
    x = torch.randint(0, 20, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
