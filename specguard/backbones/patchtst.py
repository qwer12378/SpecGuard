import torch
import torch.nn as nn

from .layers.patch_embed import PatchEmbedding
from .layers.revin import RevIN


class PatchTST(nn.Module):
    """PatchTST (Nie et al., 2023) — channel-independent."""
    def __init__(
        self,
        seq_len=336, pred_len=96, n_vars=7,
        d_model=128, n_heads=8, n_layers=3, d_ff=512,
        patch_len=16, stride=8, dropout=0.1, revin=True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.d_model = d_model

        self.revin = RevIN(n_vars) if revin else None
        self.patch_embed = PatchEmbedding(d_model, patch_len, stride, seq_len, dropout)
        self.n_patches = self.patch_embed.n_patches

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.n_patches * d_model, pred_len),
        )

    def forward(self, x, return_repr=False):
        B, T, C = x.shape
        if self.revin is not None:
            x = self.revin(x, 'norm')
        h = self.patch_embed(x)
        h = self.encoder(h)
        h = self.norm_out(h)                                     # [B*C, n_patches, d_model]
        out = self.head(h)                                       # [B*C, pred_len]
        out = out.view(B, C, self.pred_len).permute(0, 2, 1)    # [B, pred_len, C]
        if self.revin is not None:
            out = self.revin(out, 'denorm')
        if return_repr:
            return out, h
        return out
