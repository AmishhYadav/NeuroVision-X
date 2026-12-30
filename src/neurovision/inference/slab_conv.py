"""3D convolutions in slabs, so that whole-volume inference on a CPU fits in little memory.

Where PyTorch has no optimised 3D kernel for the processor (Apple silicon, for one), `conv3d`
first copies its input once per kernel element: 27 copies for a 3x3x3 kernel. A 128^3 window with
64 channels then needs 14 GB for a single layer, a 16 GB computer starts swapping, and a study
that should take seconds takes many minutes.

Cutting the input into slabs along the depth axis, with the rows of overlap the kernel needs,
computes the same sums on a part of the input at a time. Measured 2026-12-31 on an M4 with 16 GB
(float32, 6 threads): the deployed model gives identical logits with a peak of 1.9 instead of
4.9 GiB at the same speed; an nnU-Net with 128^3 windows went from swapping to 3 s per window.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

_BYTES_PER_VALUE = 4  # float32


def slab_conv3d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    groups: int = 1,
    max_buffer_mib: float = 256.0,
) -> Tensor:
    """`F.conv3d` (dilation 1, zero padding), computed slab by slab along the depth axis.

    Args:
        x: Input, `(B, C, D, H, W)`.
        weight: Kernel, `(C_out, C / groups, kD, kH, kW)`.
        bias: Bias, `(C_out,)`, or None.
        stride: Stride per axis.
        padding: Zero padding per axis.
        groups: As in `F.conv3d`.
        max_buffer_mib: Largest input copy one slab may cause. A slab has at least one output row.

    Returns:
        The same tensor `F.conv3d` returns, `(B, C_out, D', H', W')`.
    """
    k_d, k_h, k_w = weight.shape[2:]
    depth = x.shape[2]
    out_depth = (depth + 2 * padding[0] - k_d) // stride[0] + 1
    row_bytes = math.prod(x.shape) / depth * k_d * k_h * k_w * _BYTES_PER_VALUE
    rows = max(1, int(max_buffer_mib * 2**20 / row_bytes / stride[0]))
    # Padding as deep as the kernel would give slabs that see no input at all: leave those alone.
    if out_depth <= rows or padding[0] >= k_d:
        return F.conv3d(x, weight, bias, stride, padding, 1, groups)

    pieces = []
    for first in range(0, out_depth, rows):
        last = min(out_depth, first + rows) - 1
        # The input rows this slab of the output looks at; outside the volume there are zeros.
        start = first * stride[0] - padding[0]
        stop = last * stride[0] - padding[0] + k_d
        part = x[:, :, max(start, 0) : min(stop, depth)]
        before, after = max(0, -start), max(0, stop - depth)
        if before or after:
            part = F.pad(part, (0, 0, 0, 0, before, after))
        pieces.append(F.conv3d(part, weight, bias, stride, (0, *padding[1:]), 1, groups))
    return torch.cat(pieces, dim=2)


class _SlabForward:
    """Replacement `forward` of one `nn.Conv3d`; reads the module's own weights on every call."""

    def __init__(self, conv: nn.Conv3d, max_buffer_mib: float) -> None:
        self.conv = conv
        self.max_buffer_mib = max_buffer_mib

    def __call__(self, x: Tensor) -> Tensor:
        c = self.conv
        return slab_conv3d(
            x, c.weight, c.bias, c.stride, c.padding, c.groups, self.max_buffer_mib
        )  # fmt: skip


def use_slab_convolutions(model: nn.Module, max_buffer_mib: float = 256.0) -> int:
    """Makes every suitable `nn.Conv3d` of `model` compute in slabs (in place).

    Weights, parameter names and `state_dict` stay as they are. Left alone: 1x1x1 kernels (nothing
    is copied for them), dilated kernels, padding other than zeros, and padding given as a word.

    Args:
        model: Any module; meant for inference on a CPU.
        max_buffer_mib: See `slab_conv3d`.

    Returns:
        How many convolutions were changed.
    """
    changed = 0
    for module in model.modules():
        if type(module) is not nn.Conv3d or math.prod(module.kernel_size) == 1:
            continue
        if any(d != 1 for d in module.dilation) or module.padding_mode != "zeros":
            continue
        if isinstance(module.padding, str):
            continue
        module.forward = _SlabForward(module, max_buffer_mib)
        changed += 1
    logger.info("%d 3D convolutions compute in slabs of at most %g MiB", changed, max_buffer_mib)
    return changed
