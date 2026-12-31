import torch
from torch import nn

from tonicbridge.compact_roformer import SequenceBatches


def test_batching_preserves_full_attention_context():
    torch.manual_seed(17)
    block = nn.TransformerEncoderLayer(16, 4, dim_feedforward=32, dropout=0, batch_first=True).eval()
    compact = SequenceBatches(block, tokens=32).eval()
    # Time- and frequency-major inputs; noncontiguous views and a partial final batch.
    x = torch.randn(13, 7, 16)
    with torch.inference_mode():
        for sequences in (x, x.transpose(0, 1)):
            torch.testing.assert_close(compact(sequences), block(sequences), atol=2e-6, rtol=1e-5)
