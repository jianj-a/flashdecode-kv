#include <torch/extension.h>

torch::Tensor paged_decode_attention(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> k_scale, c10::optional<torch::Tensor> v_scale,
    torch::Tensor block_tables, torch::Tensor seq_lens,
    double sm_scale, int64_t partition_size, int64_t num_splits, int64_t version, int64_t elems_per_lane);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_decode_attention", &paged_decode_attention,
        "Split-KV paged decode attention (fp16/bf16 or int8 KV cache)",
        py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
        py::arg("k_scale"), py::arg("v_scale"),
        py::arg("block_tables"), py::arg("seq_lens"),
        py::arg("sm_scale"), py::arg("partition_size"), py::arg("num_splits"),
        py::arg("version") = 2, py::arg("elems_per_lane") = 16);
}
