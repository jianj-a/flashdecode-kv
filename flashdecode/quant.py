"""Symmetric INT8 quantization for the KV cache.

Granularity: one float32 scale per (block, kv_head, token), i.e. per token per
head over the head_dim vector. For a cache of shape [NB, Hkv, BS, D] the scale
tensor has shape [NB, Hkv, BS].
"""

import torch


def quantize_kv_int8(x: torch.Tensor):
    """x: [..., D] float tensor -> (int8 [..., D], float32 scale [...])."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
    q = torch.round(xf / scale.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    return q, scale


def dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.unsqueeze(-1)
