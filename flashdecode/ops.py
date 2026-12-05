import math
from functools import lru_cache

import torch

try:
    from . import _C
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "flashdecode CUDA extension is not built. Run `pip install -e . --no-build-isolation` "
        "in the repo root (needs the CUDA toolkit and a C++ compiler)."
    ) from e


@lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def choose_split(batch, num_kv_heads, max_seq_len, block_size, device, ctas_per_sm=8, min_partition=128):
    """Pick (num_splits, partition_size) so the grid fills the GPU.

    One CTA handles one (sequence, kv_head, split). With few sequences the
    grid B*Hkv is far smaller than the SM count, so long contexts are split
    into partitions that are reduced afterwards (flash-decoding).
    """
    ctas = batch * num_kv_heads
    target = ctas_per_sm * _sm_count(torch.device(device).index or 0)
    if ctas >= target or max_seq_len <= min_partition:
        return 1, max(max_seq_len, 1)
    splits = math.ceil(target / ctas)
    splits = max(1, min(splits, math.ceil(max_seq_len / min_partition)))
    partition = math.ceil(max_seq_len / splits)
    partition = math.ceil(partition / block_size) * block_size
    splits = math.ceil(max_seq_len / partition)
    return splits, partition


def paged_decode_attention(
    q,
    k_cache,
    v_cache,
    block_tables,
    seq_lens,
    *,
    max_seq_len,
    sm_scale=None,
    k_scale=None,
    v_scale=None,
    num_splits=None,
    partition_size=None,
    version=2,
    elems_per_lane=None,
    ctas_per_sm=8,
    min_partition=128,
):
    """Decode attention over a paged KV cache. See ref.py for layouts.

    max_seq_len is passed by the caller (the scheduler knows it) so the op
    never synchronises with the device and stays CUDA-Graph friendly.
    """
    B, Hq, D = q.shape
    Hkv, block_size = k_cache.shape[1], k_cache.shape[2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    if num_splits is None:
        num_splits, partition_size = choose_split(
            B, Hkv, max_seq_len, block_size, q.device, ctas_per_sm=ctas_per_sm, min_partition=min_partition
        )
    elif partition_size is None:
        partition_size = max(1, math.ceil(max_seq_len / num_splits))
    assert num_splits * partition_size >= max_seq_len, "splits do not cover max_seq_len"
    if elems_per_lane is None:
        # v2 register budget: q and acc take 2*GROUP*EPL floats per lane.
        group = Hq // Hkv
        elems_per_lane = 16 if (k_cache.dtype == torch.int8 or group <= 2) else 8
    return _C.paged_decode_attention(
        q, k_cache, v_cache, k_scale, v_scale, block_tables, seq_lens,
        float(sm_scale), int(partition_size), int(num_splits), int(version), int(elems_per_lane),
    )
