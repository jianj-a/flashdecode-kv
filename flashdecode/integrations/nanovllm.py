"""Swap nano-vllm's decode attention (flash_attn_with_kvcache) for FlashDecode-KV.

nano-vllm stores each layer's cache as [num_blocks, block_size, Hkv, D] (NHD).
The kernel reads it through a permuted, zero-copy view [num_blocks, Hkv, block_size, D].
Prefill keeps using flash-attn's varlen kernel on the fresh K/V, so only the
decode path (and, with kv_dtype="int8", the cache format) changes.

Usage (before constructing nanovllm.LLM):
    from flashdecode.integrations.nanovllm import patch
    patch(max_model_len=4096)                   # bf16 cache, our decode kernel
    patch(max_model_len=4096, kv_dtype="int8")  # int8 cache + per-(token, head) scales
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
                        num_heads, D: tl.constexpr):
    """One program per (token, head): symmetric int8 quantisation into the paged cache."""
    tok = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slot_ptr + tok)
    if slot == -1:  # padded entries of a CUDA-graph batch
        return
    offs = tl.arange(0, D)
    x = tl.load(x_ptr + tok * x_stride_tok + head * x_stride_head + offs).to(tl.float32)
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
    _quant_store_kernel[grid](key, key.stride(0), key.stride(1), k_cache, k_scale, slot_mapping, H, D)
    _quant_store_kernel[grid](value, value.stride(0), value.stride(1), v_cache, v_scale, slot_mapping, H, D)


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


def _alloc_int8(self, NB):
    L, H, D = _shapes(self)
    self.kv_cache_i8 = torch.empty(2, L, NB, self.block_size, H, D, dtype=torch.int8)
    self.kv_scale = torch.empty(2, L, NB, self.block_size, H, dtype=torch.float32)


def _assign(self, bf16, int8):
    layer_id = 0
    for module in self.model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            if bf16:
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
            if int8:
                module.k_cache_i8 = self.kv_cache_i8[0, layer_id]
                module.v_cache_i8 = self.kv_cache_i8[1, layer_id]
                module.k_scale = self.kv_scale[0, layer_id]
                module.v_scale = self.kv_scale[1, layer_id]
                if not bf16:
                    module.k_cache, module.v_cache = module.k_cache_i8, module.v_cache_i8
            layer_id += 1


def _allocate_int8_kv_cache(self):
    """Replacement for ModelRunner.allocate_kv_cache: int8 values + fp32 scales only.

    Same memory budget rule as nano-vllm, but a block costs ~half the bytes, so
    about twice as many tokens fit.
    """
    L, H, D = _shapes(self)
    block_bytes = 2 * L * self.block_size * H * (D + 4)
    self.config.num_kvcache_blocks = NB = _budget(self) // block_bytes
    assert NB > 0
    _alloc_int8(self, NB)
    _assign(self, bf16=False, int8=True)
    print(f"[flashdecode] int8 KV cache: {NB} blocks x {self.block_size} = {NB * self.block_size} tokens")


def _allocate_dual_kv_cache(self):
    """Benchmark-only: a bf16 cache AND an int8 cache with the same block ids, both
    written every step, so decode arms can be A/B-tested in one process."""
    L, H, D = _shapes(self)
    itemsize = self.config.hf_config.dtype.itemsize
    block_bytes = 2 * L * self.block_size * H * (D * itemsize + D + 4)
    self.config.num_kvcache_blocks = NB = _budget(self) // block_bytes
    assert NB > 0
    self.kv_cache = torch.empty(2, L, NB, self.block_size, H, D)
    _alloc_int8(self, NB)
    _assign(self, bf16=True, int8=True)
    print(f"[flashdecode] dual KV cache: {NB} blocks x {self.block_size} = {NB * self.block_size} tokens")


def _dequant_blocks(layer, block_tables, dtype):
    """Prefix-cache prefill over an int8 cache (e.g. a preempted request being
    re-prefilled): dequantise only the referenced blocks into a small bf16 cache
    and remap the block table onto it. Prefill is not graph-captured, so the
    data-dependent shapes here are fine; it only runs on cache hits."""
    ids = torch.unique(block_tables[block_tables >= 0])
    remap = torch.full((layer.k_cache_i8.shape[0],), -1, dtype=torch.int32, device=block_tables.device)
    remap[ids] = torch.arange(ids.numel(), dtype=torch.int32, device=block_tables.device)
    new_bt = torch.where(block_tables >= 0, remap[block_tables.clamp(min=0).long()], block_tables)
    k = (layer.k_cache_i8[ids].float() * layer.k_scale[ids].unsqueeze(-1)).to(dtype)
    v = (layer.v_cache_i8[ids].float() * layer.v_scale[ids].unsqueeze(-1)).to(dtype)
    return k, v, new_bt


def patch(max_model_len: int, version: int = 2, kv_dtype: str = "auto", k_smooth: str | None = None,
          **kernel_kwargs):
    """Monkey-patch nano-vllm. Call before constructing nanovllm.LLM.

    kv_dtype: "auto" (model dtype), "int8", or "dual" (benchmark-only, both caches).
    _STATE["active"] selects the decode arm: "flashdecode" (default), "flashdecode_int8"
    (needs int8/dual) or "flash_attn" (needs auto/dual).
    k_smooth: calibration file from bench/eval_ppl.py --save-calib. Power-of-two K
    smoothing factors are folded into q_norm / k_norm right after the weights load
    (before warm-up and CUDA-graph capture): zero runtime cost, bf16 path unchanged.
    max_model_len bounds every sequence, so the split configuration chosen at
    CUDA-graph capture time stays valid for all later replays.
    """
    import nanovllm.engine.model_runner as runner_mod
    import nanovllm.layers.attention as attn_mod

    assert kv_dtype in ("auto", "int8", "dual")
    if "orig_forward" not in _STATE:
        _STATE["orig_forward"] = attn_mod.Attention.forward
        _STATE["orig_alloc"] = runner_mod.ModelRunner.allocate_kv_cache
        _STATE["orig_load"] = runner_mod.load_model
    _STATE.update(max_model_len=max_model_len, version=version, kv_dtype=kv_dtype, kwargs=kernel_kwargs,
                  active="flashdecode_int8" if kv_dtype == "int8" else "flashdecode")

    store_kvcache = attn_mod.store_kvcache
    get_context = attn_mod.get_context
    orig_forward = _STATE["orig_forward"]
    has_bf16 = kv_dtype in ("auto", "dual")
    has_int8 = kv_dtype in ("int8", "dual")

    def forward(self, q, k, v):
        context = get_context()
        if not self.k_cache.numel():  # warm-up before the cache exists
            return orig_forward(self, q, k, v)
        if has_bf16:
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        if has_int8:
            quant_store_kvcache(k, v, self.k_cache_i8, self.v_cache_i8, self.k_scale, self.v_scale,
                                context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:  # prefix cache: attend over the cache
                if has_bf16:
                    k, v, block_table = self.k_cache, self.v_cache, context.block_tables
                else:
                    k, v, block_table = _dequant_blocks(self, context.block_tables, q.dtype)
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
        int8 = active == "flashdecode_int8"
        kc, vc = (self.k_cache_i8, self.v_cache_i8) if int8 else (self.k_cache, self.v_cache)
        return paged_decode_attention(
            q.contiguous(),
            kc.permute(0, 2, 1, 3),
            vc.permute(0, 2, 1, 3),
            context.block_tables,
            context.context_lens,
            max_seq_len=_STATE["max_model_len"],
            sm_scale=self.scale,
            k_scale=self.k_scale.permute(0, 2, 1) if int8 else None,
            v_scale=self.v_scale.permute(0, 2, 1) if int8 else None,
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
    runner_mod.ModelRunner.allocate_kv_cache = {
        "auto": _STATE["orig_alloc"], "int8": _allocate_int8_kv_cache, "dual": _allocate_dual_kv_cache,
    }[kv_dtype]


def unpatch():
    import nanovllm.engine.model_runner as runner_mod
    import nanovllm.layers.attention as attn_mod

    if "orig_forward" in _STATE:
        attn_mod.Attention.forward = _STATE["orig_forward"]
        runner_mod.ModelRunner.allocate_kv_cache = _STATE["orig_alloc"]
        runner_mod.load_model = _STATE["orig_load"]
