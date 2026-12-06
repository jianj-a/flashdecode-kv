"""Symmetric INT8 / FP8 (E4M3) quantization for the KV cache.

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


FP8_MAX = 448.0  # largest finite float8_e4m3fn


def quantize_kv_fp8(x: torch.Tensor):
    """x: [..., D] -> (float8_e4m3fn [..., D], float32 scale [...]); scale = amax / 448."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1).clamp_min(1e-8) / FP8_MAX
    q = (xf / scale.unsqueeze(-1)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def dequantize_kv_fp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.unsqueeze(-1)


def quantize_kv(x: torch.Tensor, kind: str = "int8"):
    return {"int8": quantize_kv_int8, "fp8": quantize_kv_fp8}[kind](x)
