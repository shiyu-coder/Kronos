"""Offline tests for KronosTokenizer bit packing.

Builds a tiny randomly initialised tokenizer, so there is no checkpoint download
and the whole file runs on CPU in a second or two.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.kronos import KronosTokenizer  # noqa: E402


def make_tokenizer(s1_bits, s2_bits, group_size):
    return KronosTokenizer(
        d_in=6, d_model=32, n_heads=4, ff_dim=64,
        n_enc_layers=2, n_dec_layers=2,
        ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0,
        s1_bits=s1_bits, s2_bits=s2_bits,
        beta=1.0, gamma0=1.0, gamma=1.0, zeta=1.0, group_size=group_size,
    ).eval()


@pytest.mark.parametrize("s1_bits,s2_bits,group_size", [
    (10, 10, 4),   # the released Kronos-Tokenizer-base / -2k layout
    (10, 6, 4),    # asymmetric: s1 wider than s2
    (6, 10, 4),    # asymmetric: s2 wider than s1
    (12, 8, 5),    # asymmetric with a different group size
])
def test_half_and_full_packing_agree(s1_bits, s2_bits, group_size):
    """indices_to_bits must rebuild the same bits whether indices came in split or whole.

    The half path masked both sub-tokens with codebook_dim // 2 bits, which is only
    correct when s1_bits == s2_bits.
    """
    tok = make_tokenizer(s1_bits, s2_bits, group_size)
    x = torch.randn(2, 8, 6)

    with torch.no_grad():
        idx_full = tok.encode(x, half=False)
        idx_half = tok.encode(x, half=True)
        bits_full = tok.indices_to_bits(idx_full, half=False)
        bits_half = tok.indices_to_bits(idx_half, half=True)

    assert bits_full.shape == (2, 8, s1_bits + s2_bits)
    assert bits_half.shape == bits_full.shape
    torch.testing.assert_close(bits_half, bits_full)


@pytest.mark.parametrize("s1_bits,s2_bits", [(10, 6), (6, 10)])
def test_sub_token_indices_stay_in_range(s1_bits, s2_bits):
    """Each sub-token index must fit the vocabulary its embedding table was sized for."""
    tok = make_tokenizer(s1_bits, s2_bits, group_size=4)
    with torch.no_grad():
        idx_s1, idx_s2 = tok.encode(torch.randn(2, 8, 6), half=True)
    assert int(idx_s1.max()) < 2 ** s1_bits
    assert int(idx_s2.max()) < 2 ** s2_bits
    assert int(idx_s1.min()) >= 0 and int(idx_s2.min()) >= 0


def test_decode_accepts_asymmetric_split_indices():
    """decode(half=True) is the inference path in auto_regressive_inference."""
    tok = make_tokenizer(s1_bits=10, s2_bits=6, group_size=4)
    x = torch.randn(1, 8, 6)
    with torch.no_grad():
        out = tok.decode(tok.encode(x, half=True), half=True)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
