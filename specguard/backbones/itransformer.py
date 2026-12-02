"""
iTransformer: Inverted Transformers Are Effective for Time Series Forecasting
Liu et al., ICLR 2024

Variate-as-token design: each variable is treated as a token.
"""
import torch
import torch.nn as nn
from .layers.revin import RevIN


class iTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        h = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        h = h + self.ffn(self.norm2(h))
        return h


class iTransformer(nn.Module):
    """iTransformer: variate-as-token multi-variate transformer."""
    def __init__(
        self,
        seq_len=336, pred_len=96, n_vars=7,
        d_model=128, n_heads=8, n_layers=3, d_ff=512,
        dropout=0.1, revin=True,
        # unused kwargs for compatibility
        patch_len=16, stride=8,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.d_model = d_model

        self.revin = RevIN(n_vars) if revin else None
        self.embed = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            iTransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_repr=False):
        """x: [B, T, C] -> [B, pred_len, C]"""
        if self.revin is not None:
            x = self.revin(x, 'norm')
        h = x.permute(0, 2, 1)              # [B, C, T]
        h = self.dropout(self.embed(h))      # [B, C, d_model]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        out = self.head(h)                   # [B, C, pred_len]
        out = out.permute(0, 2, 1)           # [B, pred_len, C]
        if self.revin is not None:
            out = self.revin(out, 'denorm')
        if return_repr:
            return out, h
        return out
