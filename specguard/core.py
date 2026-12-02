"""Output-side spectral correction for frozen point forecasters.

Arrays have shape [samples, horizon, channels]. Fit only on the correction
training split; call sas_select only on validation data.
"""

import torch
from torch import nn


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).square().mean()


def fit_static(pred: torch.Tensor, target: torch.Tensor, ridge: float = 1e-8) -> torch.Tensor:
    """SpecSta real gain for each one-sided FFT bin, shared across channels."""
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("pred and target must have matching [N,H,C] shapes")
    p = torch.fft.rfft(pred.float(), dim=1)
    y = torch.fft.rfft(target.float(), dim=1)
    numerator = (p.conj() * y).real.sum(dim=(0, 2))
    denominator = p.abs().square().sum(dim=(0, 2)) + ridge
    return numerator / denominator


def fit_static_bound(pred: torch.Tensor, target: torch.Tensor,
                     ridge: float = 1e-8) -> torch.Tensor:
    """SpecSta-Bound: clip each fitted frequency gain to [0, 2]."""
    return fit_static(pred, target, ridge).clamp(0, 2)


def fit_static_band(pred: torch.Tensor, target: torch.Tensor,
                    bands: int = 8, ridge: float = 1e-8) -> torch.Tensor:
    """SpecSta-Band: average fitted gains in contiguous frequency bands."""
    if bands < 1:
        raise ValueError("bands must be positive")
    gain = fit_static(pred, target, ridge)
    result = gain.clone()
    for section in torch.tensor_split(torch.arange(gain.numel()), min(bands, gain.numel())):
        result[section] = gain[section].mean()
    return result


def apply_static(pred: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    p = torch.fft.rfft(pred.float(), dim=1)
    if gain.ndim != 1 or gain.numel() != p.shape[1]:
        raise ValueError("gain must have one value per rFFT bin")
    return torch.fft.irfft(p * gain[None, :, None], n=pred.shape[1], dim=1).to(pred.dtype)


def sas_select(base_val: torch.Tensor, static_val: torch.Tensor,
               target_val: torch.Tensor) -> tuple[float, str]:
    """Setting-level route; test targets must never enter this function."""
    base = mse(base_val, target_val).item()
    score = 100 * (base - mse(static_val, target_val).item()) / base if base > 0 else 0.0
    return score, "SpecSta" if score > 0 else "SpecAda"


class SpecAda(nn.Module):
    """Forecast-conditioned, band-wise spectral corrector.

    Uses three
    one-sided spectral features per band, a 6B->hidden->hidden/2->B MLP
    with optional input context, and one shared scalar gate.
    """

    def __init__(self, horizon: int, bands: int = 8, hidden: int = 64,
                 context_length: int = 336, use_context: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        if horizon < 2 or bands < 1 or hidden < 2:
            raise ValueError("invalid horizon, bands, or hidden width")
        self.horizon = horizon
        self.bands = min(bands, horizon // 2 + 1)
        self.use_context = use_context
        self.context_length = context_length
        width = self.bands * (6 if use_context else 3)
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, self.bands),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gate = nn.Parameter(torch.tensor(-1.5))

    def _features(self, series: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.rfft(series.float().mean(dim=-1), dim=1)
        mag = spectrum.abs()
        count = mag.shape[1]
        step = max(1, count // self.bands)
        energy = mag.square().sum(dim=1) + 1e-8
        parts = []
        for band in range(self.bands):
            lo, hi = band * step, min((band + 1) * step, count)
            if lo >= count:
                parts.extend([mag.new_zeros(len(mag)) for _ in range(3)])
            else:
                group = mag[:, lo:hi]
                parts.extend((group.mean(dim=1), group.amax(dim=1),
                              group.square().sum(dim=1) / energy))
        return torch.stack(parts, dim=1)

    def forward(self, pred: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if pred.ndim != 3 or pred.shape[1] != self.horizon:
            raise ValueError("pred must have shape [N,horizon,C]")
        features = self._features(pred)
        if self.use_context:
            if context is None or context.ndim != 3 or context.shape[0] != pred.shape[0] \
                    or context.shape[1] != self.context_length or context.shape[2] != pred.shape[2]:
                raise ValueError("matching input context is required")
            features = torch.cat((features, self._features(context)), dim=1)
        delta = torch.sigmoid(self.gate) * torch.tanh(self.net(features))
        spectrum = torch.fft.rfft(pred.float(), dim=1)
        count = spectrum.shape[1]
        step = max(1, count // self.bands)
        gain = torch.ones((len(pred), count), device=pred.device, dtype=pred.dtype)
        for band in range(self.bands):
            lo, hi = band * step, min((band + 1) * step, count)
            if lo < count:
                gain[:, lo:hi] += delta[:, band:band + 1]
        return torch.fft.irfft(spectrum * gain[:, :, None], n=self.horizon, dim=1).to(pred.dtype)
