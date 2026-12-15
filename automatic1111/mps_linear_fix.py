"""Workaround for an MPS bug on AMD GPUs (Intel Mac / Hackintosh): F.linear with fewer than 16 rows returns wrong
values (30-50% off) because the transposed weight view is passed to a buggy matmul path. Seen on torch 2.2.2 AND
2.7.1 (official 2.2.2 is NOT unaffected, F.linear specifically). Making the weight contiguous first is correct.
Without this every Stable Diffusion image is pure noise. Imported by run.sh before launch.py."""
import math

import torch
import torch.nn.functional as F

_linear = F.linear
MIN_ROWS = 16


def linear(input, weight, bias=None):
    if input.device.type == "mps" and input.dim() >= 1 and weight.dim() == 2 and math.prod(input.shape[:-1]) < MIN_ROWS:
        out = input @ weight.t().contiguous()
        return out if bias is None else out + bias
    return _linear(input, weight, bias)


F.linear = linear
