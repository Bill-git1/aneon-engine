#include "core/cpu_ops.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int q_heads = 2;
    constexpr int kv_heads = 1;
    constexpr int head_dim = 12;
    constexpr int q_stride = head_dim * 2;
    constexpr int rot_dim = 8;
    constexpr int pos = 2048;
    constexpr float theta = 10000000.0f;
    std::vector<float> q(q_heads * q_stride), k(kv_heads * head_dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.03125f * (i + 1);
    for (size_t i = 0; i < k.size(); ++i) k[i] = -0.0625f * (i + 1);
    const auto q_original = q;
    const auto k_original = k;

    float cos_row[rot_dim / 2], sin_row[rot_dim / 2];
    for (int j = 0; j < rot_dim / 2; ++j) {
        float angle = pos / std::pow(theta, float(2 * j) / rot_dim);
        cos_row[j] = std::cos(angle);
        sin_row[j] = std::sin(angle);
    }
    ane_lm::apply_rope_cached(q.data(), k.data(), q_heads, kv_heads,
                              head_dim, q_stride, head_dim, rot_dim, pos, theta,
                              cos_row, sin_row);

    float max_error = 0;
    auto check = [&](const std::vector<float>& before, const std::vector<float>& after,
                     int heads, int stride) {
        for (int h = 0; h < heads; ++h) {
            for (int j = 0; j < rot_dim / 2; ++j) {
                const float a = before[h * stride + j];
                const float b = before[h * stride + j + rot_dim / 2];
                max_error = std::max(max_error, std::fabs(after[h * stride + j] -
                    (a * cos_row[j] - b * sin_row[j])));
                max_error = std::max(max_error, std::fabs(after[h * stride + j + rot_dim / 2] -
                    (a * sin_row[j] + b * cos_row[j])));
            }
            for (int j = rot_dim; j < stride; ++j) {
                max_error = std::max(max_error,
                    std::fabs(after[h * stride + j] - before[h * stride + j]));
            }
        }
    };
    check(q_original, q, q_heads, q_stride);
    check(k_original, k, kv_heads, head_dim);

    auto q_uncached = q_original;
    auto k_uncached = k_original;
    ane_lm::apply_rope_cached(q_uncached.data(), k_uncached.data(), q_heads, kv_heads,
                              head_dim, q_stride, head_dim, rot_dim, pos, theta,
                              nullptr, nullptr);
    for (size_t i = 0; i < q.size(); ++i)
        max_error = std::max(max_error, std::fabs(q[i] - q_uncached[i]));
    for (size_t i = 0; i < k.size(); ++i)
        max_error = std::max(max_error, std::fabs(k[i] - k_uncached[i]));
    std::printf("Qwen rotate-half cached/uncached max error: %.8g\n", max_error);
    return max_error < 1e-5f ? 0 : 1;
}
