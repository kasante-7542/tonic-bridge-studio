"""The two speed rewrites in vendor/sepreformer must compute exactly what the original SepReformer did."""

import math

import torch

from tonicbridge.vendor import sepreformer


def test_gcfn_depthwise_matches_conv1d():
    torch.manual_seed(0)
    block = sepreformer.GCFN(16, dropout_rate=0.0).eval()
    with torch.no_grad():
        block.Layer_scale.layer_scale.fill_(1.0)  # make the conv path count in the output
        x = torch.randn(3, 50, 16)
        y = block.net1(x)
        original = block.depthwise(y.permute(0, 2, 1)).permute(0, 2, 1)  # as upstream
        want = x + block.Layer_scale(block.net2(original))
        assert torch.allclose(block(x), want, atol=1e-5)


def test_relative_position_attention_matches_original_formula():
    torch.manual_seed(0)
    heads, d, n, maxlen = 4, 32, 40, 16  # n > maxlen: distances are clamped, as in the original
    mha = sepreformer.MultiHeadAttention(heads, d, dropout_rate=0.0).eval()
    pe = sepreformer.RelativePositionalEncoding(d, heads, maxlen)
    x = torch.randn(2, n, d)
    with torch.no_grad():
        got = mha(x, pe(n, x.device))
        # upstream: pos_k = pe_k(clamp(i - j) + maxlen) as an [n, n, d_k] tensor, B = q · pos_k per pair
        pos = torch.arange(n)
        pos_k = pe.pe_k((pos[:, None] - pos[None, :]).clamp(-maxlen, maxlen - 1) + maxlen)
        xs = mha.layer_norm(x)
        q = mha.linear_q(xs).view(2, n, heads, d // heads).transpose(1, 2)
        k = mha.linear_k(xs).view(2, n, heads, d // heads).transpose(1, 2)
        v = mha.linear_v(xs).view(2, n, heads, d // heads).transpose(1, 2)
        pos_term = torch.einsum("bhid,ijd->bhij", q, pos_k)
        attn = torch.softmax((q @ k.transpose(-2, -1) + pos_term) / math.sqrt(d // heads), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(2, n, d)
        want = mha.Layer_scale(mha.linear_out(out))
    assert torch.allclose(got, want, atol=1e-5)


def test_snake_activation():
    s = sepreformer.Snake(0.5)
    x = torch.linspace(-3, 3, 11)
    assert torch.allclose(s(x), x + torch.sin(0.5 * x) ** 2 / 0.5, atol=1e-6)
