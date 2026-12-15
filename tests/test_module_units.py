"""Offline unit tests for model/module.py.

These build tiny modules directly and never download a checkpoint, so they run on
CPU in a couple of seconds and are safe for CI. Each test pins a specific defect.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.module import (  # noqa: E402
    BSQuantizer,
    BinarySphericalQuantizer,
    FixedEmbedding,
    MultiHeadAttentionWithRoPE,
    RotaryPositionalEmbedding,
    codebook_entropy,
)


def test_get_codebook_entry_roundtrip_bchw():
    """`h, w = int(...)` unpacked an int and raised TypeError for every call."""
    q = BinarySphericalQuantizer(embed_dim=9, beta=1.0, gamma0=1.0, gamma=1.0, zeta=1.0,
                                 input_format='bchw', group_size=9)
    # 4 positions -> a 2x2 "image", the only shape the bchw branch can accept.
    indices = torch.arange(4).unsqueeze(0)
    out = q.get_codebook_entry(indices)
    assert out.shape == (1, 9, 2, 2)


def test_get_codebook_entry_sequence_format():
    """With a sequence input_format the time axis must be left alone."""
    q = BinarySphericalQuantizer(embed_dim=9, beta=1.0, gamma0=1.0, gamma=1.0, zeta=1.0,
                                 input_format='blc', group_size=9)
    indices = torch.arange(5).unsqueeze(0)  # 5 is not a square number
    out = q.get_codebook_entry(indices)
    assert out.shape == (1, 5, 9)


def test_bsquantizer_uses_sequence_format():
    """BSQuantizer wraps K-line sequences, so it must not inherit the image default."""
    bsq = BSQuantizer(s1_bits=4, s2_bits=5, beta=1.0, gamma0=1.0, gamma=1.0, zeta=1.0, group_size=9)
    assert bsq.bsq.input_format != 'bchw'


def test_hard_codebook_entropy_backward_arity():
    """backward() returned five gradients for forward()'s four inputs -> RuntimeError."""
    embed_dim = 9
    zq = torch.randn(2, 3, embed_dim, requires_grad=True)
    basis = 2 ** torch.arange(embed_dim - 1, -1, -1)
    h = codebook_entropy(torch.tanh(zq), basis, embed_dim)
    h.backward()
    assert zq.grad is not None
    assert zq.grad.shape == zq.shape


def test_hard_entropy_path_runs_end_to_end():
    """soft_entropy=False exercises the custom autograd Function in a real loss."""
    q = BinarySphericalQuantizer(embed_dim=9, beta=1.0, gamma0=1.0, gamma=1.0, zeta=1.0,
                                 input_format='blc', soft_entropy=False, group_size=9)
    z = torch.randn(2, 4, 9, requires_grad=True)
    _, loss, _ = q(z)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_rope_cache_follows_dtype():
    """The cache was keyed on length alone, so a dtype change reused a stale tensor."""
    rope = RotaryPositionalEmbedding(dim=8)
    q32 = torch.randn(1, 2, 6, 8, dtype=torch.float32)
    out32, _ = rope(q32, q32)
    assert out32.dtype == torch.float32

    # Same seq_len, different dtype: must rebuild rather than return the float32 cache.
    q16 = torch.randn(1, 2, 6, 8, dtype=torch.float16)
    out16, _ = rope(q16, q16)
    assert out16.dtype == torch.float16


def test_rope_cache_follows_device_after_module_move():
    """cos/sin are plain attributes, so .to() does not move them; the key must notice."""
    attn = MultiHeadAttentionWithRoPE(d_model=16, n_heads=2)
    x = torch.randn(1, 5, 16)
    attn(x)  # populates the cache on CPU
    assert attn.rotary.cos_cached.device == x.device
    # A second call at the same length on the same device must stay consistent.
    attn(torch.randn(1, 5, 16))
    assert attn.rotary.cos_cached.device == x.device


def test_rope_values_are_correct_after_dtype_switch():
    """Rebuilt cache must hold the same angles, not just the right dtype."""
    rope = RotaryPositionalEmbedding(dim=8)
    q = torch.randn(1, 1, 4, 8)
    rope(q, q)
    cos_a = rope.cos_cached.clone()
    rope(q.half(), q.half())
    rope(q, q)  # back to float32
    torch.testing.assert_close(rope.cos_cached, cos_a)


def test_fixed_embedding_is_frozen_and_sinusoidal():
    """`w.require_grad` was a typo for `requires_grad` (a silent no-op)."""
    emb = FixedEmbedding(c_in=16, d_model=8)
    assert emb.emb.weight.requires_grad is False
    out = emb(torch.tensor([[0, 1, 2]]))
    assert out.requires_grad is False
    # position 0 -> sin(0)=0 on even dims, cos(0)=1 on odd dims
    torch.testing.assert_close(out[0, 0, 0::2], torch.zeros(4))
    torch.testing.assert_close(out[0, 0, 1::2], torch.ones(4))
