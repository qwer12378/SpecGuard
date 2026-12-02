import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Patch embedding for time series (channel-independent).
    Input:  [B, T, C]
    Output: [B*C, N_patches, d_model]
    """
    def __init__(self, d_model: int, patch_len: int, stride: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model), requires_grad=True)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        """x: [B, T, C] -> [B*C, N_patches, d_model]"""
        B, T, C = x.shape
        x = x.permute(0, 2, 1).reshape(B * C, T)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = self.proj(x)
        x = x + self.pos_embed
        return self.dropout(x)
