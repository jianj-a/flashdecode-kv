from .quant import dequantize_kv_fp8, dequantize_kv_int8, quantize_kv, quantize_kv_fp8, quantize_kv_int8
from .ref import paged_decode_ref

__all__ = [
    "paged_decode_attention",
    "paged_decode_ref",
    "quantize_kv_int8",
    "dequantize_kv_int8",
    "quantize_kv_fp8",
    "dequantize_kv_fp8",
    "quantize_kv",
    "choose_split",
]


def __getattr__(name):
    # The CUDA ops are imported lazily so the reference code and CPU tests
    # work even when the extension has not been built.
    if name in ("paged_decode_attention", "choose_split"):
        from . import ops

        return getattr(ops, name)
    raise AttributeError(name)
