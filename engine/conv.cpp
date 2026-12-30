// CPU-only regression for the N=1 layout change and the untouched N>1 path.
#include "ggml-cpu.h"
#include <cstdio>
#include <initializer_list>

int main() {
    for (int batch : {1, 2}) {
        auto *ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
        auto *kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 2, 3);
        auto *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 7, 5, 2, batch);
        auto *x = static_cast<float *>(input->data);
        auto *w = static_cast<ggml_fp16_t *>(kernel->data);
        for (int i = 0; i < ggml_nelements(input); ++i) x[i] = i % 17 - 8;
        for (int i = 0; i < ggml_nelements(kernel); ++i) w[i] = ggml_fp32_to_fp16(i % 7 - 3);
        auto *y = ggml_conv_2d(ctx, kernel, input, 1, 1, 0, 0, 1, 1);
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS ||
            !ggml_is_contiguous(y) || y->type != GGML_TYPE_F32 ||
            y->ne[0] != 5 || y->ne[1] != 3 || y->ne[2] != 3 || y->ne[3] != batch) return 1;
        for (int i = 0; i < 45 * batch; ++i) {
            float expected = 0;
            for (int j = 0; j < 18; ++j) {
                int offset = (i / 45 * 2 + j / 9) * 35 + (i / 5 % 3 + j / 3 % 3) * 7 + i % 5 + j % 3;
                expected += x[offset] * ((i / 15 % 3 * 18 + j) % 7 - 3);
            }
            if (static_cast<float *>(y->data)[i] != expected) {
                std::fprintf(stderr, "conv N=%d mismatch at %d\n", batch, i);
                return 1;
            }
        }
        ggml_free(ctx);
        std::printf("conv N=%d OK\n", batch);
    }
}
