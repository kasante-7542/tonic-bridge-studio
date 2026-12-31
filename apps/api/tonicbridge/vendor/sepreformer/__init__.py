"""SepReformer, as adapted by SepACap (Lanzendörfer, Pinkl, Grötschla, 2025) — inference only.

Derived from https://github.com/dmlguq456/SepReformer (models/*/modules/{module,network}.py, Apache-2.0,
see LICENSE in this folder). Changes, made by TonicBridge to load the published SepACap weights
(https://huggingface.co/Tino3141/sepacap, MIT) whose training code is no longer online:

* GELU in the audio encoder, down-sampling convs and CLA blocks is a SNAKE activation
  x + sin²(αx)/α with one learned scalar α (the paper's "periodic activations"; the checkpoint stores
  them as `*.gelu.alpha` / `*.linear3.0.alpha`).
* Encoder / decoder stages hold `num_patterns` repeats of (global block, local block[, speaker
  attention]) in ModuleLists instead of the fixed g_block_1/l_block_1/... attributes.
* The decoder up-samples with learned transposed convolutions (`separator.upconv`) instead of
  interpolation.
* Training-only code (aux outputs, logging decorators, dropout at inference) removed or unused.
* Relative-position attention runs one sequence at a time (same result, ~1/7 of the peak memory).
* Speed (T500: 6.5 s -> 4.1 s per 4 s window, outputs equal to 1e-13): the GCFN depthwise conv is computed as
  shifted multiply-adds in [B, T, C] layout instead of transposing to Conv1d; the relative-position term is
  (q @ Eᵀ) gathered at each pair's distance instead of n small matmuls against an [n, n, d] tensor.
  tests/test_sepreformer.py checks both against the original formulas.

The architecture was reconstructed from the checkpoint's parameter names and shapes; loading it with
strict=True checks every tensor matches.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Snake(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, x):
        a = self.alpha
        return x + torch.sin(a * x).pow(2) / (a + 1e-9)


class LayerScale(nn.Module):
    def __init__(self, dims, input_size, init=1.0e-5):
        super().__init__()
        shape = {1: (input_size,), 2: (1, input_size), 3: (1, 1, input_size)}[dims]
        self.layer_scale = nn.Parameter(torch.ones(*shape) * init)

    def forward(self, x):
        return x * self.layer_scale


class GCFN(nn.Module):
    def __init__(self, in_channels, dropout_rate):
        super().__init__()
        self.net1 = nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, in_channels * 6))
        self.depthwise = nn.Conv1d(in_channels * 6, in_channels * 6, 3, padding=1, groups=in_channels * 6)
        self.net2 = nn.Sequential(nn.GLU(), nn.Dropout(dropout_rate), nn.Linear(in_channels * 3, in_channels),
                                  nn.Dropout(dropout_rate))
        self.Layer_scale = LayerScale(3, in_channels)

    def forward(self, x):  # [B, T, C]
        y = self.net1(x)
        # depthwise conv (kernel 3, padding 1) along time, computed in place in [B, T, C] layout: same
        # result as Conv1d on [B, C, T] without the two full-size transposes (40% of GPU time on a T500)
        w = self.depthwise.weight[:, 0, :]  # [C, 3]
        p = F.pad(y, (0, 0, 1, 1))
        out = torch.addcmul(self.depthwise.bias, y, w[:, 1])
        out.addcmul_(p[:, :-2], w[:, 0]).addcmul_(p[:, 2:], w[:, 2])
        return x + self.Layer_scale(self.net2(out))


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, in_channels, dropout_rate):
        super().__init__()
        self.d_k, self.h = in_channels // n_head, n_head
        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear_q = nn.Linear(in_channels, in_channels)
        self.linear_k = nn.Linear(in_channels, in_channels)
        self.linear_v = nn.Linear(in_channels, in_channels)
        self.linear_out = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.Layer_scale = LayerScale(3, in_channels)

    def forward(self, x, pos_k):
        if pos_k is not None and x.size(0) > 1:
            # One sequence at a time: the relative-position term is [T, heads, T] per sequence, and the
            # decoder runs 7 voices as a batch, so batching them needs ~7x the memory for the same result.
            return torch.cat([self._forward(x[i:i + 1], pos_k) for i in range(x.size(0))])
        return self._forward(x, pos_k)

    def _forward(self, x, pos_k):
        b = x.size(0)
        x = self.layer_norm(x)
        q = self.linear_q(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, -1, self.h, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1))
        if pos_k is not None:
            # q·E[r(i,j)] for every pair = (q @ Eᵀ) gathered at r(i,j): one GEMM + a gather, instead of the
            # original n small batched matmuls against an [n, n, d] tensor (same values)
            table, index = pos_k
            rel = torch.matmul(q, table.t())  # [b, h, n, rows]
            scores = scores + rel.gather(-1, index.expand(b, self.h, -1, -1))
        attn = torch.softmax(scores / math.sqrt(self.d_k), dim=-1)
        out = torch.matmul(self.dropout(attn), v).transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
        return self.Layer_scale(self.dropout(self.linear_out(out)))


class EGA(nn.Module):
    def __init__(self, in_channels, num_mha_heads, dropout_rate):
        super().__init__()
        self.block = nn.ModuleDict({
            "self_attn": MultiHeadAttention(num_mha_heads, in_channels, dropout_rate),
            "linear": nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, in_channels), nn.Sigmoid()),
        })

    def forward(self, x, pos_k):  # x: [B, F, T]
        down = F.adaptive_avg_pool1d(x, pos_k[1].shape[-1]).permute(0, 2, 1)
        x = x.permute(0, 2, 1)
        down = self.block["self_attn"](down, pos_k).permute(0, 2, 1)
        up = F.interpolate(down, size=x.shape[1]).permute(0, 2, 1)
        return x + self.block["linear"](x) * up  # [B, T, F]


class CLA(nn.Module):
    def __init__(self, in_channels, kernel_size, dropout_rate):
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear1 = nn.Linear(in_channels, in_channels * 2)
        self.GLU = nn.GLU()
        self.dw_conv_1d = nn.Conv1d(in_channels, in_channels, kernel_size, padding="same", groups=in_channels)
        self.linear2 = nn.Linear(in_channels, 2 * in_channels)
        self.BN = nn.BatchNorm1d(2 * in_channels)
        self.linear3 = nn.Sequential(Snake(), nn.Linear(2 * in_channels, in_channels), nn.Dropout(dropout_rate))
        self.Layer_scale = LayerScale(3, in_channels)

    def forward(self, x):  # [B, T, F]
        y = self.GLU(self.linear1(self.layer_norm(x)))
        y = self.dw_conv_1d(y.permute(0, 2, 1)).permute(0, 2, 1)
        y = self.BN(self.linear2(y).permute(0, 2, 1)).permute(0, 2, 1)
        return x + self.Layer_scale(self.linear3(y))


class GlobalBlock(nn.Module):
    def __init__(self, in_channels, num_mha_heads, dropout_rate):
        super().__init__()
        self.block = nn.ModuleDict({"ega": EGA(in_channels, num_mha_heads, dropout_rate),
                                    "gcfn": GCFN(in_channels, dropout_rate)})

    def forward(self, x, pos_k):  # [B, F, T] -> [B, F, T]
        return self.block["gcfn"](self.block["ega"](x, pos_k)).permute(0, 2, 1)


class LocalBlock(nn.Module):
    def __init__(self, in_channels, kernel_size, dropout_rate):
        super().__init__()
        self.block = nn.ModuleDict({"cla": CLA(in_channels, kernel_size, dropout_rate),
                                    "gcfn": GCFN(in_channels, dropout_rate)})

    def forward(self, x):  # [B, F, T] -> [B, F, T]
        return self.block["gcfn"](self.block["cla"](x.permute(0, 2, 1))).permute(0, 2, 1)


class SpkAttention(nn.Module):
    def __init__(self, in_channels, num_mha_heads, dropout_rate):
        super().__init__()
        self.self_attn = MultiHeadAttention(num_mha_heads, in_channels, dropout_rate)
        self.feed_forward = GCFN(in_channels, dropout_rate)

    def forward(self, x, num_spk):  # [B*S, F, T]
        b, f, t = x.shape
        x = x.view(b // num_spk, num_spk, f, t).permute(0, 3, 1, 2).contiguous().view(-1, num_spk, f)
        x = x + self.self_attn(x, None)
        x = x.view(b // num_spk, t, num_spk, f).permute(0, 2, 3, 1).contiguous().view(b, f, t)
        return self.feed_forward(x.permute(0, 2, 1)).permute(0, 2, 1)


class DownConvLayer(nn.Module):
    def __init__(self, in_channels, samp_kernel_size):
        super().__init__()
        self.down_conv = nn.Conv1d(in_channels, in_channels, samp_kernel_size, stride=2,
                                   padding=(samp_kernel_size - 1) // 2, groups=in_channels)
        self.BN = nn.BatchNorm1d(in_channels)
        self.gelu = Snake()

    def forward(self, x):
        return self.gelu(self.BN(self.down_conv(x)))


class SepEncStage(nn.Module):
    def __init__(self, num_patterns, global_blocks, local_blocks, down_conv_layer, down_conv=True):
        super().__init__()
        self.g_blocks = nn.ModuleList([GlobalBlock(**global_blocks) for _ in range(num_patterns)])
        self.l_blocks = nn.ModuleList([LocalBlock(**local_blocks) for _ in range(num_patterns)])
        self.downconv = DownConvLayer(**down_conv_layer) if down_conv else None

    def forward(self, x, pos_k):
        for g, l in zip(self.g_blocks, self.l_blocks):
            x = l(g(x, pos_k))
        skip = x
        if self.downconv is not None:
            x = self.downconv(x)
        return x, skip


class SpkSplitStage(nn.Module):
    def __init__(self, in_channels, num_spks):
        super().__init__()
        self.linear = nn.Sequential(nn.Conv1d(in_channels, 4 * in_channels * num_spks, 1), nn.GLU(dim=-2),
                                    nn.Conv1d(2 * in_channels * num_spks, in_channels * num_spks, 1))
        self.norm = nn.GroupNorm(1, in_channels, eps=1e-8)
        self.num_spks = num_spks

    def forward(self, x):
        x = self.linear(x)
        b, _, t = x.shape
        return self.norm(x.view(b * self.num_spks, -1, t))


class SepDecStage(nn.Module):
    def __init__(self, num_spks, num_patterns, global_blocks, local_blocks, spk_attention):
        super().__init__()
        self.g_blocks = nn.ModuleList([GlobalBlock(**global_blocks) for _ in range(num_patterns)])
        self.l_blocks = nn.ModuleList([LocalBlock(**local_blocks) for _ in range(num_patterns)])
        self.spk_attn = nn.ModuleList([SpkAttention(**spk_attention) for _ in range(num_patterns)])
        self.num_spk = num_spks

    def forward(self, x, pos_k):
        for g, l, s in zip(self.g_blocks, self.l_blocks, self.spk_attn):
            x = s(l(g(x, pos_k)), self.num_spk)
        return x


class RelativePositionalEncoding(nn.Module):
    def __init__(self, in_channels, num_heads, maxlen, embed_v=False):
        super().__init__()
        self.maxlen = maxlen
        self.pe_k = nn.Embedding(2 * maxlen, in_channels // num_heads)

    def forward(self, n: int, device):
        """(table, index): embedding rows for the distances that occur, and index[i, j] into them, so that
        table[index[i, j]] == pe_k(clamp(i - j)) as in the original (which built the [n, n, d] tensor)."""
        pos = torch.arange(n, device=device)
        rows = (pos[:, None] - pos[None, :]).clamp(-self.maxlen, self.maxlen - 1) + self.maxlen
        lo, hi = int(rows.min()), int(rows.max())
        return self.pe_k.weight[lo:hi + 1], (rows - lo)[None, None]


class Separator(nn.Module):
    def __init__(self, num_stages, relative_positional_encoding, enc_stage, spk_split_stage, simple_fusion,
                 dec_stage):
        super().__init__()
        self.num_stages = num_stages
        ch = simple_fusion["out_channels"]
        self.pos_emb = RelativePositionalEncoding(**relative_positional_encoding)
        self.enc_stages = nn.ModuleList([SepEncStage(**enc_stage, down_conv=True) for _ in range(num_stages)])
        self.bottleneck_G = SepEncStage(**enc_stage, down_conv=False)
        self.spk_split_block = SpkSplitStage(**spk_split_stage)
        self.upconv = nn.ModuleList([nn.ConvTranspose1d(ch, ch, 2, stride=2) for _ in range(num_stages)])
        self.simple_fusion = nn.ModuleList([nn.Conv1d(ch * 2, ch, 1) for _ in range(num_stages)])
        self.dec_stages = nn.ModuleList([SepDecStage(**dec_stage) for _ in range(num_stages)])

    def forward(self, x):  # [B, F, L]
        unit = 2 ** self.num_stages
        rest = (-x.shape[-1]) % unit
        if rest:
            x = F.pad(x, (0, rest))
        pos_k = self.pos_emb(x.shape[-1] // unit, x.device)
        skips = []
        for stage in self.enc_stages:
            x, skip = stage(x, pos_k)
            skips.append(self.spk_split_block(skip))
        x, _ = self.bottleneck_G(x, pos_k)
        x = self.spk_split_block(x)
        for i in range(self.num_stages):
            skip = skips[self.num_stages - 1 - i]
            x = self.upconv[i](x)
            x = F.pad(x, (0, skip.shape[-1] - x.shape[-1])) if x.shape[-1] < skip.shape[-1] else x[..., :skip.shape[-1]]
            x = self.simple_fusion[i](torch.cat([x, skip], dim=1))
            x = self.dec_stages[i](x, pos_k)
        return x


class OutputLayer(nn.Module):
    def __init__(self, in_channels, out_channels, num_spks, masking=False):
        super().__init__()
        self.masking, self.num_spks = masking, num_spks
        self.end_conv1x1 = nn.Sequential(nn.Linear(out_channels, 4 * out_channels), nn.GLU(),
                                         nn.Linear(2 * out_channels, in_channels))

    def forward(self, x, enc):  # x: [B*S, F, L'], enc: [B, N, L]
        x = self.end_conv1x1(x[..., :enc.shape[-1]].permute(0, 2, 1)).permute(0, 2, 1)
        bs, n, length = x.shape
        b = bs // self.num_spks
        if self.masking:
            x = F.relu(x) * enc.unsqueeze(1).expand(b, self.num_spks, n, length).reshape(bs, n, length)
        return x.view(b, self.num_spks, n, length).transpose(0, 1)  # [S, B, N, L]


class AudioEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, bias):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, groups=groups, bias=bias)
        self.gelu = Snake()

    def forward(self, x):  # [B, T]
        return self.gelu(self.conv1d(x.unsqueeze(1)))


class FeatureProjector(nn.Module):
    def __init__(self, num_channels, in_channels, out_channels, kernel_size, bias):
        super().__init__()
        self.norm = nn.GroupNorm(1, num_channels, eps=1e-8)
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, bias=bias)

    def forward(self, x):
        return self.conv1d(self.norm(x))


class SepReformer(nn.Module):
    def __init__(self, num_stages, num_spks, module_audio_enc, module_feature_projector, module_separator,
                 module_output_layer, module_audio_dec):
        super().__init__()
        self.num_spks = num_spks
        self.audio_encoder = AudioEncoder(**module_audio_enc)
        self.feature_projector = FeatureProjector(**module_feature_projector)
        self.separator = Separator(**module_separator)
        self.out_layer = OutputLayer(**module_output_layer)
        self.audio_decoder = nn.ConvTranspose1d(**module_audio_dec)
        # training-time auxiliary heads: present so the checkpoint loads strictly, never run
        self.out_layer_bn = nn.ModuleList([OutputLayer(**module_output_layer, masking=True) for _ in range(num_stages)])
        self.decoder_bn = nn.ModuleList([nn.ConvTranspose1d(**module_audio_dec) for _ in range(num_stages)])

    def forward(self, x):  # x: [B, T] mono -> [B, S, T]
        enc = self.audio_encoder(x)
        sep = self.separator(self.feature_projector(enc))
        outs = self.out_layer(sep, enc)  # [S, B, N, L]
        audio = torch.stack([self.audio_decoder(outs[i]).squeeze(1) for i in range(self.num_spks)], dim=1)
        return audio[..., : x.shape[-1]]


def load(weights: str, config: dict, device: str = "cpu") -> SepReformer:
    """Build the model from the `config.model` section of modelMusicSep.yaml and load weights strictly."""
    model = SepReformer(**config)
    state = torch.load(weights, map_location="cpu", weights_only=True)  # tensors only: no pickled code runs
    state = state.get("model_state", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
