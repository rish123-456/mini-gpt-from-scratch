import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minigpt.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer  # noqa: E402

TEXT = ("the cat sat on the mat. the cat ate the rat. "
        "then the cat sat on the hat, and the rat ran!\n") * 20


def test_char_roundtrip():
    tok = CharTokenizer().train(TEXT)
    assert tok.decode(tok.encode(TEXT)) == TEXT
    assert tok.vocab_size == len(set(TEXT))


def test_bpe_roundtrip_and_compression():
    tok = BPETokenizer().train(TEXT, vocab_size=300)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8")) / 2        # merges must compress
    assert 256 < tok.vocab_size <= 300                  # stops early once nothing is left to merge


def test_bpe_handles_unseen_text_and_unicode():
    tok = BPETokenizer().train(TEXT, vocab_size=280)
    s = "naïve café — नमस्ते 123"
    assert tok.decode(tok.encode(s)) == s                  # byte fallback: nothing is ever unknown


def test_bpe_learns_frequent_words():
    tok = BPETokenizer().train(TEXT, vocab_size=320)
    assert len(tok.encode(" cat")) == 1


def test_save_load():
    for tok in (CharTokenizer().train(TEXT), BPETokenizer().train(TEXT, vocab_size=290)):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tok.json")
            tok.save(p)
            tok2 = load_tokenizer(p)
            assert tok2.encode(TEXT) == tok.encode(TEXT)
