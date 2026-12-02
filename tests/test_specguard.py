import numpy as np
import pytest
import torch

from specguard import (SpecAda, apply_static, fit_static, fit_static_band,
                       fit_static_bound, sas_select)


@pytest.mark.parametrize("horizon", [24, 25])
def test_specsta_recovers_shared_gain(horizon):
    torch.manual_seed(3)
    pred = torch.randn(12, horizon, 4)
    target = 1.25 * pred
    gain = fit_static(pred, target)
    assert torch.allclose(gain, torch.full_like(gain, 1.25), atol=1e-5)
    assert torch.allclose(apply_static(pred, gain), target, atol=1e-5)


def test_static_variants_and_sas_route():
    pred = torch.randn(10, 24, 2)
    target = 3 * pred
    assert fit_static_bound(pred, target).max().item() == pytest.approx(2)
    band = fit_static_band(pred, target, bands=4)
    assert len(band) == 13
    assert torch.allclose(band, torch.full_like(band, 3), atol=1e-5)
    score, chosen = sas_select(pred, target, target)
    assert score == pytest.approx(100)
    assert chosen == "SpecSta"
    assert sas_select(target, pred, target)[1] == "SpecAda"


def test_specada_identity_at_zero_gate_and_odd_horizon():
    torch.manual_seed(4)
    model = SpecAda(horizon=25, bands=8, context_length=32)
    with torch.no_grad():
        model.gate.fill_(-30)
    pred = torch.randn(5, 25, 3)
    context = torch.randn(5, 32, 3)
    result = model(pred, context)
    assert result.shape == pred.shape
    assert torch.allclose(result, pred, atol=1e-5)


def test_sas_zero_base_loss_is_finite():
    perfect = torch.zeros(2, 12, 1)
    score, chosen = sas_select(perfect, perfect, perfect)
    assert np.isfinite(score)
    assert chosen == "SpecAda"
