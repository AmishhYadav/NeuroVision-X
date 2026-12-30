"""Tests for neurovision.inference.slab_conv: the same numbers as nn.Conv3d, in smaller pieces."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neurovision.inference import slab_conv
from neurovision.inference.slab_conv import slab_conv3d, use_slab_convolutions


@pytest.mark.parametrize("depth", [7, 12])
@pytest.mark.parametrize(
    ("kernel", "stride", "padding", "groups"),
    [
        (3, 1, 1, 1),
        (3, 2, 1, 1),
        (3, 1, 0, 1),
        (5, 1, 2, 1),
        (2, 2, 0, 1),
        (3, 1, 1, 4),
        ((3, 1, 1), (2, 1, 1), (1, 0, 0), 1),
        ((1, 3, 3), (1, 2, 2), (0, 1, 1), 2),
        ((5, 3, 3), (3, 1, 1), (2, 1, 1), 1),
        (3, 1, 2, 1),
        (2, 1, 3, 1),  # padding deeper than the kernel
    ],
)
def test_same_result_as_conv3d(kernel, stride, padding, groups, depth) -> None:
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, kernel, stride, padding, groups=groups).double()
    x = torch.randn(2, 4, depth, 6, 9, dtype=torch.float64)
    expected = conv(x)
    for mib in (1e-6, 0.02, 1e6):  # one output row at a time, a few rows, everything at once
        out = slab_conv3d(x, conv.weight, conv.bias, conv.stride, conv.padding, groups, mib)
        assert out.shape == expected.shape
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)


def test_buffer_limit_sets_the_number_of_slabs(monkeypatch) -> None:
    calls = []
    real = F.conv3d

    def counted(x, *args):
        calls.append(tuple(x.shape))
        return real(x, *args)

    monkeypatch.setattr(slab_conv.F, "conv3d", counted)
    conv = nn.Conv3d(2, 3, 3, padding=1, bias=False)
    x = torch.randn(1, 2, 16, 8, 8)
    # One input row costs 2 * 8 * 8 values * 27 copies * 4 bytes = 13,824 bytes; allow four rows.
    slab_conv3d(x, conv.weight, None, (1, 1, 1), (1, 1, 1), 1, max_buffer_mib=4 * 13824 / 2**20)
    assert len(calls) == 4  # 16 output rows
    assert all(shape[2] == 6 for shape in calls)  # four rows and one of overlap on each side


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Conv3d(1, 4, 3, padding=1)
        self.b = nn.Conv3d(4, 4, 3, stride=2, padding=1)
        self.one = nn.Conv3d(4, 4, 1)
        self.dilated = nn.Conv3d(4, 4, 3, padding=2, dilation=2)
        self.same = nn.Conv3d(4, 4, 3, padding="same")
        self.mirror = nn.Conv3d(4, 2, 3, padding=1, padding_mode="reflect")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in (self.a, self.b, self.one, self.dilated, self.same, self.mirror):
            x = torch.relu(layer(x))
        return x


def test_whole_model_output_gradients_and_weights() -> None:
    torch.manual_seed(1)
    model = Tiny()
    x = torch.randn(1, 1, 12, 12, 12)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    expected = model(x)
    expected.sum().backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad()

    assert use_slab_convolutions(model, max_buffer_mib=0.01) == 2  # only a and b qualify
    out = model(x)
    out.sum().backward()  # Grad-CAM needs gradients through these layers
    torch.testing.assert_close(out, expected)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, grads[name])
    assert list(model.state_dict()) == list(before)

    # New weights loaded afterwards are used: nothing was copied when the model was changed.
    model.load_state_dict({k: torch.zeros_like(v) for k, v in before.items()})
    assert model(x).abs().sum() == 0
