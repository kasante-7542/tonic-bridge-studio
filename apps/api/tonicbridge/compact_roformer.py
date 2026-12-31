"""Inference layout for the two registered stereo Mel-Band RoFormers on small CUDA cards."""

import torch
from torch import nn


class SequenceBatches(nn.Module):
    """Run whole attention sequences in smaller batches; never slice the attended dimension.

    The time transformer sees [bands, time, features]; the frequency transformer sees
    [times, bands, features]. In either case the first dimension is independent in eval mode.
    """

    def __init__(self, block: nn.Module, tokens: int = 3072):
        super().__init__()
        self.block = block
        self.tokens = tokens

    def forward(self, x):
        batch = max(1, self.tokens // x.shape[1])
        if len(x) <= batch:
            return self.block(x)
        # Allocate in the block's output dtype (autocast), without holding a list and a second cat buffer.
        first = self.block(x[:batch])
        out = first.new_empty(x.shape)
        out[:batch] = first
        for i in range(batch, len(x), batch):
            out[i:i + batch] = self.block(x[i:i + batch])
        return out


def configure(separator) -> bool:
    """Called after audio-separator loads and verifies a checkpoint, before the first prediction."""
    engine = separator.model_instance
    if (getattr(engine, 'effective_precision', None) != 'autocast'
            or getattr(engine, 'roformer_model_type', None) != 'mel_band_roformer'
            or getattr(engine, 'is_torch_compiled', False)
            or torch.get_autocast_dtype('cuda') != torch.float16):
        return False
    model = engine.model_run
    # CUDA autocast already uses fp16 operands for Linear. Store them in that form once, instead
    # of keeping both fp32 weights and a cast cache in VRAM. Norms, rotary angles and FFT stay fp32.
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            layer.half()
    for pair in model.layers:
        for i, block in enumerate(pair):
            pair[i] = SequenceBatches(block).eval()
    torch.cuda.empty_cache()  # release old fp32 allocations before inference or other desktop GPU use
    return True
