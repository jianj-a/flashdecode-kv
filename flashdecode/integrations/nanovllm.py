"""Swap nano-vllm's decode attention (flash_attn_with_kvcache) for FlashDecode-KV.

nano-vllm stores each layer's cache as [num_blocks, block_size, Hkv, D] (NHD).
The kernel reads it through a permuted, zero-copy view [num_blocks, Hkv, block_size, D].
Prefill keeps using flash-attn's varlen kernel on the fresh K/V, so only the
decode path (and, with kv_dtype="int8", the cache format) changes.

Usage (before constructing nanovllm.LLM):
    from flashdecode.integrations.nanovllm import patch
    patch(max_model_len=4096)                   # bf16 cache, our decode kernel
    patch(max_model_len=4096, kv_dtype="int8")  # int8 cache + per-(token, head) scales
    patch(max_model_len=4096, kv_dtype="fp8")   # float8 e4m3 cache + per-(token, head) scales
    patch(max_model_len=4096, kv_dtype="int8", k_smooth="calib.pt")  # + K smoothing folded into weights
"""

import torch
import triton
import triton.language as tl

from flashdecode.ksmooth import fold_into_qwen3, load_factors
from flashdecode.ops import paged_decode_attention

_STATE = {}


@triton.jit
def _quant_store_kernel(x_ptr, x_stride_tok, x_stride_head, cache_ptr, scale_ptr, slot_ptr,
                        num_heads, D: tl.constexpr, IS_FP8: tl.constexpr):
    """One program per (token, head): symmetric int8 / fp8-e4m3 quantisation into the paged cache."""
    tok = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_ptr + tok)
    if slot == -1:  # padded entries of a CUDA-graph batch
        return
    offs = tl.arange(0, D)
    x = tl.load(x_ptr + tok * x_stride_tok + head * x_stride_head + offs).to(tl.float32)
    if IS_FP8:
        scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8) / 448.0
        y = tl.math.div_rn(x, scale)  # IEEE division, same as torch
        y = tl.minimum(tl.maximum(y, -448.0), 448.0)
        # Triton lowers fp32->e4m3 through bf16, i.e. rounds twice (272.16 -> 272 -> 256, not 288).
        # Round onto the e4m3 grid in fp32 first (nearest-even); the final cast is then exact.
        b = y.to(tl.int32, bitcast=True)
        b = (b + 0x7FFFF + ((b >> 20) & 1)) & ~0xFFFFF  # normals: keep 3 mantissa bits
        normal = b.to(tl.float32, bitcast=True)
        sub = ((y * 512.0 + 12582912.0) - 12582912.0) / 512.0  # subnormals: step 2^-9
        q = tl.where(tl.abs(y) < 0.015625, sub, normal).to(tl.float8e4nv)
    else:
        scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8) / 127.0
        y = x / scale
        q = tl.where(y >= 0, tl.floor(y + 0.5), tl.ceil(y - 0.5))  # round half away from zero
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    row = slot.to(tl.int64) * num_heads + head  # cache viewed as [NB*BS, Hkv, D]
    tl.store(cache_ptr + row * D + offs, q)
    tl.store(scale_ptr + row, scale)


def quant_store_kvcache(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping):
    N, H, D = key.shape
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert k_cache.is_contiguous() and k_scale.is_contiguous()
    grid = (N, H)
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    _quant_store_kernel[grid](key, key.stride(0), key.stride(1), k_cache, k_scale, slot_mapping, H, D, fp8)
    _quant_store_kernel[grid](value, value.stride(0), value.stride(1), v_cache, v_scale, slot_mapping, H, D, fp8)


def _budget(self):
    config = self.config
    free, total = torch.cuda.mem_get_info()
    used = total - free
    peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
    current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    return int(total * config.gpu_memory_utilization - used - peak + current)


def _shapes(self):
    hf = self.config.hf_config
    H = hf.num_key_value_heads // self.world_size
    D = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
    return hf.num_hidden_layers, H, D


_QDTYPE = {"int8": torch.int8, "fp8": torch.float8_e4m3fn}


def _alloc_quant(self, NB, kind):
    L, H, D = _shapes(self)
    cache = torch.empty(2, L, NB, self.block_size, H, D, dtype=_QDTYPE[kind])
    scale = torch.empty(2, L, NB, self.block_size, H, dtype=torch.float32)
    setattr(self, f"kv_cache_{kind}", cache)
    setattr(self, f"kv_scale_{kind}", scale)


def _assign(self, bf16, kinds):
    """Point each attention layer at its slices. Quantized caches live in
    module.q_cache[kind] = (k_cache, v_cache, k_scale, v_scale)."""
    layer_id = 0
    for module in self.model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            module.q_cache = {}
            if bf16:
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
            for kind in kinds:
                c, sc = getattr(self, f"kv_cache_{kind}"), getattr(self, f"kv_scale_{kind}")
                module.q_cache[kind] = (c[0, layer_id], c[1, layer_id], sc[0, layer_id], sc[1, layer_id])
            if not bf16:  # nano-vllm checks k_cache.numel() to know the cache exists
                module.k_cache, module.v_cache = module.q_cache[kinds[0]][:2]
            layer_id += 1


def _allocator(bf16: bool, kinds: tuple):
    """Replacement for ModelRunner.allocate_kv_cache. Same memory-budget rule as
    nano-vllm; a quantized cache costs D + 4 bytes per (token, head) instead of
    2*D, so about twice as many tokens fit. bf16 + kinds together is benchmark-only:
    every cache is written each step so decode arms can be A/B-tested in one process."""

    def allocate(self):
        L, H, D = _shapes(self)
        per_tok_head = (D * self.config.hf_config.dtype.itemsize if bf16 else 0) + len(kinds) * (D + 4)
        block_bytes = 2 * L * self.block_size * H * per_tok_head
        self.config.num_kvcache_blocks = NB = _budget(self) // block_bytes
        assert NB > 0
        if bf16:
            self.kv_cache = torch.empty(2, L, NB, self.block_size, H, D)
        for kind in kinds:
            _alloc_quant(self, NB, kind)
        _assign(self, bf16, kinds)
        name = "+".join((["bf16"] if bf16 else []) + list(kinds))
        print(f"[flashdecode] {name} KV cache: {NB} blocks x {self.block_size} = {NB * self.block_size} tokens")

    return allocate


# kv_dtype -> (bf16 cache?, quantized caches)
_LAYOUTS = {"auto": (True, ()), "int8": (False, ("int8",)), "fp8": (False, ("fp8",)),
            "dual": (True, ("int8",)), "dual3": (True, ("int8", "fp8"))}


def _dequant_blocks(layer, block_tables, dtype, kind):
    """Prefix-cache prefill over an int8 cache (e.g. a preempted request being
    re-prefilled): dequantise only the referenced blocks into a small bf16 cache
    and remap the block table onto it. Prefill is not graph-captured, so the
    data-dependent shapes here are fine; it only runs on cache hits."""
    kc, vc, ks, vs = layer.q_cache[kind]
    ids = torch.unique(block_tables[block_tables >= 0])
    remap = torch.full((kc.shape[0],), -1, dtype=torch.int32, device=block_tables.device)
    remap[ids] = torch.arange(ids.numel(), dtype=torch.int32, device=block_tables.device)
    new_bt = torch.where(block_tables >= 0, remap[block_tables.clamp(min=0).long()], block_tables)
    k = (kc[ids].float() * ks[ids].unsqueeze(-1)).to(dtype)
    v = (vc[ids].float() * vs[ids].unsqueeze(-1)).to(dtype)
    return k, v, new_bt


def patch(max_model_len: int, version: int = 2, kv_dtype: str = "auto", k_smooth: str | None = None,
          **kernel_kwargs):
    """Monkey-patch nano-vllm. Call before constructing nanovllm.LLM.

    kv_dtype: "auto" (model dtype), "int8", "fp8", or benchmark-only "dual" (bf16 + int8)
    / "dual3" (bf16 + int8 + fp8).
    _STATE["active"] selects the decode arm: "flashdecode" (default), "flashdecode_int8",
    "flashdecode_fp8" (need that cache) or "flash_attn" (needs a bf16 cache).
    k_smooth: calibration file from bench/eval_ppl.py --save-calib. Power-of-two K
    smoothing factors are folded into q_norm / k_norm right after the weights load
    (before warm-up and CUDA-graph capture): zero runtime cost, bf16 path unchanged.
    max_model_len bounds every sequence, so the split configuration chosen at
    CUDA-graph capture time stays valid for all later replays.
    """
    import nanovllm.engine.model_runner as runner_mod
    import nanovllm.layers.attention as attn_mod

    assert kv_dtype in _LAYOUTS, kv_dtype
    has_bf16, kinds = _LAYOUTS[kv_dtype]
    if "orig_forward" not in _STATE:
        _STATE["orig_forward"] = attn_mod.Attention.forward
        _STATE["orig_alloc"] = runner_mod.ModelRunner.allocate_kv_cache
        _STATE["orig_load"] = runner_mod.load_model
    _STATE.update(max_model_len=max_model_len, version=version, kv_dtype=kv_dtype, kwargs=kernel_kwargs,
                  active="flashdecode" if has_bf16 else f"flashdecode_{kinds[0]}")

    store_kvcache = attn_mod.store_kvcache
    get_context = attn_mod.get_context
    orig_forward = _STATE["orig_forward"]

    def forward(self, q, k, v):
        context = get_context()
        if not self.k_cache.numel():  # warm-up before the cache exists
            return orig_forward(self, q, k, v)
        if has_bf16:
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        for kc, vc, ks, vs in getattr(self, "q_cache", {}).values():
            quant_store_kvcache(k, v, kc, vc, ks, vs, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:  # prefix cache: attend over the cache
                if has_bf16:
                    k, v, block_table = self.k_cache, self.v_cache, context.block_tables
                else:
                    k, v, block_table = _dequant_blocks(self, context.block_tables, q.dtype, kinds[0])
            else:
                block_table = None
            return attn_mod.flash_attn_varlen_func(
                q, k, v, max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale, causal=True, block_table=block_table)

        active = _STATE["active"]
        if active == "flash_attn":
            return attn_mod.flash_attn_with_kvcache(
                q.unsqueeze(1), self.k_cache, self.v_cache, cache_seqlens=context.context_lens,
                block_table=context.block_tables, softmax_scale=self.scale, causal=True)
        kind = active.removeprefix("flashdecode_") if active != "flashdecode" else None
        if kind:
            kc, vc, ks, vs = self.q_cache[kind]
            ks, vs = ks.permute(0, 2, 1), vs.permute(0, 2, 1)
        else:
            kc, vc, ks, vs = self.k_cache, self.v_cache, None, None
        return paged_decode_attention(
            q.contiguous(),
            kc.permute(0, 2, 1, 3),
            vc.permute(0, 2, 1, 3),
            context.block_tables,
            context.context_lens,
            max_seq_len=_STATE["max_model_len"],
            sm_scale=self.scale,
            k_scale=ks,
            v_scale=vs,
            version=_STATE["version"],
            **_STATE["kwargs"],
        )  # [B, Hq, D]; the caller flattens to [B, Hq*D] exactly as with flash-attn's [B, 1, Hq, D]

    attn_mod.Attention.forward = forward
    if k_smooth is None:
        runner_mod.load_model = _STATE["orig_load"]
    else:
        factors = load_factors(k_smooth, pow2=True)
        orig_load = _STATE["orig_load"]

        def load_model(model, path):
            orig_load(model, path)
            fold_into_qwen3([m for m in model.modules() if hasattr(m, "q_norm") and hasattr(m, "k_norm")], factors)
            print(f"[flashdecode] folded K smoothing ({k_smooth}) into {len(factors)} layers")

        runner_mod.load_model = load_model
    runner_mod.ModelRunner.allocate_kv_cache = _STATE["orig_alloc"] if kv_dtype == "auto" else _allocator(has_bf16, kinds)


def unpatch():
    import nanovllm.engine.model_runner as runner_mod
    import nanovllm.layers.attention as attn_mod

    if "orig_forward" in _STATE:
        attn_mod.Attention.forward = _STATE["orig_forward"]
        runner_mod.ModelRunner.allocate_kv_cache = _STATE["orig_alloc"]
        runner_mod.load_model = _STATE["orig_load"]
