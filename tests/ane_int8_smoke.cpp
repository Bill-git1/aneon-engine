#include "core/ane_runtime.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    constexpr int dim = 64;
    std::vector<uint16_t> weights(dim * dim, 0x3f80); // BF16 1.0
    std::vector<float> input(dim, 1.0f);
    std::vector<float> output(dim, 0.0f);
    ane_lm::ane_init();
    if (!ane_lm::ane_available()) {
        std::fprintf(stderr, "ANE unavailable\n");
        return 1;
    }
    auto* kernel = ane_lm::ane_compile_matmul(weights.data(), dim, dim);
    if (!kernel) {
        std::fprintf(stderr, "%s ANE compilation failed\n", ane_lm::ane_use_int8() ? "INT8" : "FP16");
        return 2;
    }
    const bool ok = ane_lm::ane_matvec(kernel, output.data(), input.data(), dim, dim);
    if (const char* seconds = std::getenv("ANE_SMOKE_STRESS_SECONDS")) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(std::atoi(seconds));
        while (std::chrono::steady_clock::now() < until) {
            if (!ane_lm::ane_matvec(kernel, output.data(), input.data(), dim, dim)) return 11;
        }
    }
    ane_lm::ane_free(kernel);
    if (!ok) {
        std::fprintf(stderr, "ANE evaluation failed\n");
        return 3;
    }
    float max_error = 0.0f;
    for (float value : output) max_error = std::fmax(max_error, std::fabs(value - dim));
    std::printf("%s ANE matmul: expected=%d first=%.3f max_error=%.3f\n",
                ane_lm::ane_use_int8() ? "INT8" : "FP16", dim, output.front(), max_error);
    if (max_error > 1.0f) return 4;

    auto* fused = ane_lm::ane_compile_fused_3(weights.data(), dim,
                                              weights.data(), dim,
                                              weights.data(), dim, dim);
    if (!fused) return 5;
    std::vector<float> fused_output(dim * 3);
    const bool fused_ok = ane_lm::ane_matvec(fused, fused_output.data(), input.data(), dim, dim * 3);
    ane_lm::ane_free(fused);
    if (!fused_ok || std::fabs(fused_output.back() - dim) > 1.0f) return 6;
    std::printf("Fused 3-projection ANE: last=%.3f\n", fused_output.back());

    auto* oproj = ane_lm::ane_compile_oproj_add(weights.data(), dim, dim);
    if (!oproj) return 7;
    std::vector<float> residual(dim, 0.0f);
    const bool oproj_ok = ane_lm::ane_eval_oproj_add(oproj, output.data(),
                                                      input.data(), residual.data(), dim, dim);
    ane_lm::ane_free(oproj);
    if (!oproj_ok || std::fabs(output.front() - dim) > 1.0f) return 8;
    std::printf("O projection ANE: first=%.3f\n", output.front());

    std::vector<uint16_t> small_weights(dim * dim, 0x3c80); // BF16 1/64
    auto* ffn = ane_lm::ane_compile_fused_ffn_resadd(
        small_weights.data(), small_weights.data(), small_weights.data(), dim, dim);
    if (!ffn) return 9;
    const bool ffn_ok = ane_lm::ane_eval_fused_ffn_resadd(
        ffn, output.data(), input.data(), residual.data(), dim);
    ane_lm::ane_free(ffn);
    if (!ffn_ok || output.front() < 0.6f || output.front() > 0.9f) return 10;
    std::printf("FFN ANE: first=%.3f\n", output.front());
    return 0;
}
