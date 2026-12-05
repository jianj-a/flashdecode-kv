"""K channel smoothing for INT8 KV caches, folded into Qwen3's q_norm / k_norm.

Qwen3's post-RoPE keys have a few huge channels, so a per-(token, head) INT8
scale rounds most other channels to zero. With one factor s per (layer, channel)
we store k/s and use q*s: q.k is unchanged, the stored keys are flat.

s is shared by all heads and equal within each RoPE pair (i, i + D/2), so it
commutes with the (neox-style) rotation and can be folded into the per-head
RMSNorm weights that Qwen3 applies right before RoPE:

    q_norm.weight *= s,   k_norm.weight /= s

With pow2=True every s is a power of two, so the folded bf16 weights are exact
and so is every scaled intermediate: the bf16 forward pass is bit-identical to
the unfolded model, and only the int8 rounding changes.
"""

import torch


def factors_from_calib(pair_max: dict, alpha: float = 1.0, pow2: bool = True) -> dict:
    """pair_max: layer -> [D/2] max over calibration tokens/heads of sqrt(k_i^2 + k_{i+D/2}^2).
    Returns layer -> [D] float32 factor with geometric mean 1."""
    out = {}
    for layer, pair in pair_max.items():
        sp = pair.float().clamp_min(1e-6) ** alpha
        sp = sp / sp.log().mean().exp()
        if pow2:
            sp = torch.exp2(torch.round(torch.log2(sp)))
        out[int(layer)] = torch.cat([sp, sp]).cpu()
    return out


def save_calib(path: str, pair_max: dict, meta: dict):
    torch.save(dict(pair_max={int(k): v.float().cpu() for k, v in pair_max.items()}, meta=meta), path)


def load_factors(path: str, alpha: float = 1.0, pow2: bool = True) -> dict:
    return factors_from_calib(torch.load(path)["pair_max"], alpha, pow2)


@torch.no_grad()
def fold_into_qwen3(attn_modules, factors: dict):
    """attn_modules: Qwen3 attention modules in layer order, each with q_norm / k_norm."""
    attn_modules = list(attn_modules)
    assert len(attn_modules) == len(factors), (len(attn_modules), len(factors))
    for i, m in enumerate(attn_modules):
        s = factors[i].to(m.q_norm.weight.device)
        assert s.numel() == m.q_norm.weight.numel()
        m.q_norm.weight.copy_((m.q_norm.weight.float() * s).to(m.q_norm.weight.dtype))
        m.k_norm.weight.copy_((m.k_norm.weight.float() / s).to(m.k_norm.weight.dtype))
