"""CUDA kernel vs the PyTorch reference. Skipped when CUDA or the extension is missing."""

import pytest
import torch

from flashdecode import paged_decode_ref
from flashdecode.testing import make_paged_kv, quantize_cache

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)
try:
    from flashdecode.ops import paged_decode_attention
except ImportError as e:
    pytest.skip(f"extension not built: {e}", allow_module_level=True)

SEQ_LENS = [1, 17, 300, 0, 1029, 64]
# (version, elems_per_lane); v1 ignores elems_per_lane
IMPLS = [(1, 16), (2, 8), (2, 16)]


def _run(q, k, v, bt, sl, num_splits=None, **kw):
    return paged_decode_attention(q, k, v, bt, sl, max_seq_len=max(SEQ_LENS), num_splits=num_splits, **kw)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("group", [1, 2, 4, 8])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("num_splits", [1, 3, None])
@pytest.mark.parametrize("impl", IMPLS)
def test_matches_ref(dtype, head_dim, group, block_size, num_splits, impl):
    torch.manual_seed(0)
    Hkv = 2
    k, v, bt, sl = make_paged_kv(SEQ_LENS, Hkv, head_dim, block_size, dtype, "cuda")
    q = torch.randn(len(SEQ_LENS), Hkv * group, head_dim, device="cuda", dtype=dtype)
    out = _run(q, k, v, bt, sl, num_splits=num_splits, version=impl[0], elems_per_lane=impl[1])
    ref = paged_decode_ref(q, k, v, bt, sl)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("kind", ["int8", "fp8"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_int8_matches_ref(dtype, num_splits, impl, kind, head_dim):
    torch.manual_seed(0)
    Hkv, D, G = 4, head_dim, 4
    k, v, bt, sl = make_paged_kv(SEQ_LENS, Hkv, D, 16, dtype, "cuda")
    kq, vq, ks, vs = quantize_cache(k, v, kind)
    q = torch.randn(len(SEQ_LENS), Hkv * G, D, device="cuda", dtype=dtype)

    out = _run(q, kq, vq, bt, sl, num_splits=num_splits, k_scale=ks, v_scale=vs, version=impl[0], elems_per_lane=impl[1])
    # same quantized inputs -> must match tightly
    ref_q = paged_decode_ref(q, kq, vq, bt, sl, k_scale=ks, v_scale=vs)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref_q, atol=tol, rtol=tol)
    # vs full precision -> quantisation error only, reported for the README
    ref_fp = paged_decode_ref(q, k, v, bt, sl)
    err = (out.float() - ref_fp.float()).abs().max().item()
    print(f"{kind} KV max abs error vs fp ({dtype}): {err:.4e}")
    assert err < (0.1 if kind == "int8" else 0.25)


@pytest.mark.parametrize("impl", IMPLS)
def test_empty_and_single_token(impl):
    k, v, bt, sl = make_paged_kv([0, 1], 1, 64, 16, torch.float16, "cuda")
    q = torch.randn(2, 1, 64, device="cuda", dtype=torch.float16)
    out = paged_decode_attention(q, k, v, bt, sl, max_seq_len=1, num_splits=2, partition_size=1,
                                 version=impl[0], elems_per_lane=impl[1])
    assert torch.all(out[0] == 0)
    # a single token: attention output equals its V vector
    torch.testing.assert_close(out[1, 0], v[bt[1, 0], 0, 0], atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("quant", [None, "int8", "fp8"])
def test_nhd_layout_view(dtype, impl, quant):
    """vLLM / nano-vllm store the cache as [NB, BS, Hkv, D]; we read it through a permuted view."""
    torch.manual_seed(0)
    Hkv, D, G, BS = 8, 128, 2, 256
    k, v, bt, sl = make_paged_kv(SEQ_LENS, Hkv, D, BS, dtype, "cuda")
    # materialise NHD storage, then view it back as [NB, Hkv, BS, D] without copying
    k_nhd = k.permute(0, 2, 1, 3).contiguous()
    v_nhd = v.permute(0, 2, 1, 3).contiguous()
    k_view, v_view = k_nhd.permute(0, 2, 1, 3), v_nhd.permute(0, 2, 1, 3)
    assert not k_view.is_contiguous()
    q = torch.randn(len(SEQ_LENS), Hkv * G, D, device="cuda", dtype=dtype)
    kw = dict(version=impl[0], elems_per_lane=impl[1])
    if quant:
        kq, vq, ks, vs = quantize_cache(k_nhd, v_nhd, quant)  # scales [NB, BS, Hkv]
        kq, vq = kq.permute(0, 2, 1, 3), vq.permute(0, 2, 1, 3)
        ks, vs = ks.permute(0, 2, 1), vs.permute(0, 2, 1)
        out = _run(q, kq, vq, bt, sl, k_scale=ks, v_scale=vs, **kw)
        ref = paged_decode_ref(q, kq, vq, bt, sl, k_scale=ks, v_scale=vs)
    else:
        out = _run(q, k_view, v_view, bt, sl, **kw)
        ref = paged_decode_ref(q, k, v, bt, sl)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_error_vs_flash_attn_bf16():
    """On nano-vllm's real setup (bf16, NHD, block 256, Qwen3 GQA) our error vs an fp32
    reference must not be worse than flash-attn's own error."""
    fa = pytest.importorskip("flash_attn")
    torch.manual_seed(0)
    Hkv, D, G, BS = 8, 128, 2, 256
    seq_lens = [1, 255, 256, 257, 1000, 3000, 4096, 17]
    k, v, bt, sl = make_paged_kv(seq_lens, Hkv, D, BS, torch.bfloat16, "cuda")
    k_nhd, v_nhd = k.permute(0, 2, 1, 3).contiguous(), v.permute(0, 2, 1, 3).contiguous()
    q = torch.randn(len(seq_lens), Hkv * G, D, device="cuda", dtype=torch.bfloat16)
    scale = D ** -0.5

    ref = paged_decode_ref(q.float(), k.float(), v.float(), bt, sl, sm_scale=scale)  # fp32 oracle
    ours = paged_decode_attention(q, k_nhd.permute(0, 2, 1, 3), v_nhd.permute(0, 2, 1, 3), bt, sl,
                                  max_seq_len=4096, sm_scale=scale)
    theirs = fa.flash_attn_with_kvcache(q.unsqueeze(1), k_nhd, v_nhd, cache_seqlens=sl, block_table=bt,
                                        softmax_scale=scale, causal=True).squeeze(1)
    err_ours = (ours.float() - ref).abs().max().item()
    err_fa = (theirs.float() - ref).abs().max().item()
    diff = (ours.float() - theirs.float()).abs().max().item()
    print(f"\nmax |err| vs fp32: ours {err_ours:.3e}  flash-attn {err_fa:.3e}  |ours-fa| {diff:.3e}")
    assert err_ours <= err_fa * 1.5 + 1e-3


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_nanovllm_int8_store_matches_torch_quant(kind):
    pytest.importorskip("triton")
    from flashdecode.integrations.nanovllm import quant_store_kvcache

    torch.manual_seed(0)
    NB, BS, H, D, N = 4, 256, 8, 128, 37
    k = torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(N, H, D, device="cuda", dtype=torch.bfloat16)
    qdtype = torch.int8 if kind == "int8" else torch.float8_e4m3fn
    kc = torch.zeros(NB, BS, H, D, device="cuda", dtype=qdtype)
    vc = torch.zeros_like(kc)
    ks = torch.zeros(NB, BS, H, device="cuda", dtype=torch.float32)
    vs = torch.zeros_like(ks)
    slots = torch.randperm(NB * BS, device="cuda")[:N].int()
    slots[5] = -1  # padded entry must be skipped
    quant_store_kvcache(k, v, kc, vc, ks, vs, slots)

    from flashdecode import quantize_kv
    kq_ref, ks_ref = quantize_kv(k, kind)
    valid = slots != -1
    s = slots[valid].long()
    got_q = kc.view(-1, H, D)[s]
    got_s = ks.view(-1, H)[s]
    torch.testing.assert_close(got_s, ks_ref[valid], rtol=1e-6, atol=0)
    if kind == "int8":
        # rounding of exact .5 ties may differ by one step
        assert (got_q.int() - kq_ref[valid].int()).abs().max() <= 1
    else:
        # IEEE division + single round-to-nearest-even on both sides -> identical values
        # (bytes may differ only in the sign of zero)
        assert torch.equal(got_q.float(), kq_ref[valid].float())
    # exactly the valid slots were written; the -1 entry wrote nothing
    assert int((kc.float() != 0).any(-1).sum()) == int(valid.sum()) * H


def test_nanovllm_int8_prefix_dequant_blocks():
    from types import SimpleNamespace

    from flashdecode import dequantize_kv_int8, quantize_kv_int8
    from flashdecode.integrations.nanovllm import _dequant_blocks

    torch.manual_seed(0)
    NB, BS, H, D = 10, 256, 8, 128
    k = torch.randn(NB, BS, H, D, device="cuda")
    v = torch.randn(NB, BS, H, D, device="cuda")
    kq, ks = quantize_kv_int8(k)
    vq, vs = quantize_kv_int8(v)
    layer = SimpleNamespace(q_cache={"int8": (kq, vq, ks, vs)})
    bt = torch.tensor([[7, 2, -1], [5, 7, 9]], dtype=torch.int32, device="cuda")
    kk, vv, nbt = _dequant_blocks(layer, bt, torch.bfloat16, "int8")
    assert kk.shape[0] == 4 and nbt[0, 2] == -1
    for b in range(2):
        for j in range(3):
            if bt[b, j] >= 0:
                exp = dequantize_kv_int8(kq[bt[b, j]], ks[bt[b, j]]).to(torch.bfloat16)
                torch.testing.assert_close(kk[nbt[b, j]], exp)


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_eval_fake_quant_matches_kernel_int8(kind):
    """The PPL harness's int8_tok_head fake-quant must model exactly what the kernel
    computes from a real int8 cache: same quantizer, same fp32 attention."""
    pytest.importorskip("transformers")
    pytest.importorskip("pandas")
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "eval_ppl", pathlib.Path(__file__).resolve().parents[1] / "bench" / "eval_ppl.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    torch.manual_seed(0)
    Hkv, D, G, BS, L = 8, 128, 2, 16, 333
    k, v, bt, sl = make_paged_kv([L], Hkv, D, BS, torch.bfloat16, "cuda")
    kq, vq, ks, vs = quantize_cache(k, v, kind)
    q = torch.randn(1, Hkv * G, D, device="cuda", dtype=torch.bfloat16)
    out = paged_decode_attention(q, kq, vq, bt, sl, max_seq_len=L, k_scale=ks, v_scale=vs)

    nb = (L + BS - 1) // BS
    blocks = bt[0, :nb].long()
    kd = k[blocks].permute(1, 0, 2, 3).reshape(Hkv, -1, D)[:, :L].float().unsqueeze(0)  # [1,Hkv,L,D]
    vd = v[blocks].permute(1, 0, 2, 3).reshape(Hkv, -1, D)[:, :L].float().unsqueeze(0)
    bits = 8 if kind == "int8" else "fp8"
    kf, vf = ev.fake_quant(kd, bits, "head"), ev.fake_quant(vd, bits, "head")
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().unsqueeze(2), kf, vf, enable_gqa=True).squeeze(2)
    torch.testing.assert_close(out.float(), ref, atol=8e-3, rtol=8e-3)


def test_ksmooth_pow2_fold_is_exact():
    """Folding power-of-two K smoothing into q_norm / k_norm must scale the post-RoPE
    bf16 keys by exactly 1/s and queries by exactly s (nano-vllm's own RMSNorm and
    RoPE), so the bf16 forward pass is unchanged bit for bit."""
    pytest.importorskip("nanovllm")
    from types import SimpleNamespace

    from nanovllm.layers.layernorm import RMSNorm
    from nanovllm.layers.rotary_embedding import apply_rotary_emb

    from flashdecode.ksmooth import factors_from_calib, fold_into_qwen3

    torch.manual_seed(0)
    N, Hq, Hkv, D = 64, 16, 8, 128
    q_norm, k_norm = RMSNorm(D).cuda().bfloat16(), RMSNorm(D).cuda().bfloat16()
    with torch.no_grad():
        q_norm.weight.copy_(torch.rand(D) * 2 + 0.1)
        k_norm.weight.copy_(torch.rand(D) * 2 + 0.1)
    pair = torch.rand(D // 2) ** 4 * 300 + 0.5  # a few big channels, like Qwen3
    s = factors_from_calib({0: pair}, pow2=True)[0].cuda()
    assert torch.equal(torch.exp2(torch.log2(s).round()), s) and torch.equal(s[: D // 2], s[D // 2:])
    assert s.max() / s.min() >= 64

    x_q = torch.randn(N, Hq, D, device="cuda", dtype=torch.bfloat16) * 3
    x_k = torch.randn(N, Hkv, D, device="cuda", dtype=torch.bfloat16) * 3
    ang = torch.rand(N, 1, D // 2, device="cuda") * 100
    cos, sin = ang.cos(), ang.sin()

    # as in inference: with autograd on, torch.compile's first call can round one element differently
    @torch.no_grad()
    def post_rope():
        return (apply_rotary_emb(q_norm(x_q.clone()), cos, sin), apply_rotary_emb(k_norm(x_k.clone()), cos, sin))

    q0, k0 = post_rope()
    fold_into_qwen3([SimpleNamespace(q_norm=q_norm, k_norm=k_norm)], {0: s.cpu()})
    q1, k1 = post_rope()
    assert torch.equal(q1, (q0.float() * s).to(q0.dtype))
    assert torch.equal(k1, (k0.float() / s).to(k0.dtype))
    # scores are identical: each product q_i * k_i is scaled by s_i / s_i = 1 exactly
    torch.testing.assert_close(q1.float() * k1.float().repeat_interleave(2, 1),
                               q0.float() * k0.float().repeat_interleave(2, 1), rtol=0, atol=0)


def test_fp8_quantizer_roundtrip():
    """Every float8_e4m3fn value times its scale must round-trip; max element maps to 448."""
    from flashdecode import dequantize_kv_fp8, quantize_kv_fp8

    torch.manual_seed(0)
    x = torch.randn(64, 8, 128, device="cuda") * torch.logspace(-3, 3, 128, device="cuda")
    q, s = quantize_kv_fp8(x)
    assert q.dtype == torch.float8_e4m3fn and s.shape == x.shape[:-1]
    assert torch.equal(q.float().abs().amax(-1), torch.full_like(s, 448.0))
    rel = ((dequantize_kv_fp8(q, s) - x).abs() / x.abs().amax(-1, keepdim=True)).max().item()
    assert rel <= 2 ** -4 + 1e-6  # half an e4m3 step at the top binade
