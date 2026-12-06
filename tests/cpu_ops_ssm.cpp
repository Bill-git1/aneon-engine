#include "core/cpu_ops.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

int main() {
    constexpr int K = 4;
    constexpr int V = 3;
    float state[K * V] = {0.2f, -0.3f, 0.5f, 0.7f, -0.1f, 0.4f,
                          -0.6f, 0.8f, 0.2f, 0.3f, 0.9f, -0.2f};
    float expected[K * V];
    std::copy(state, state + K * V, expected);
    const float q[K] = {0.1f, -0.4f, 0.3f, 0.2f};
    const float k[K] = {0.2f, 0.5f, -0.1f, 0.6f};
    const float v[V] = {0.7f, -0.2f, 0.8f};
    const float decay = 0.63f;
    const float beta = 0.78f;

    for (float& x : expected) x *= decay;
    float prediction[V] = {};
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < V; ++j)
            prediction[j] += expected[i * V + j] * k[i];
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < V; ++j)
            expected[i * V + j] += k[i] * beta * (v[j] - prediction[j]);
    float expected_y[V] = {};
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < V; ++j)
            expected_y[j] += expected[i * V + j] * q[i];

    float actual_y[V] = {};
    ane_lm::ssm_step(actual_y, state, q, k, v, decay, beta, K, V);
    float max_error = 0;
    for (int i = 0; i < K * V; ++i)
        max_error = std::max(max_error, std::fabs(state[i] - expected[i]));
    for (int j = 0; j < V; ++j)
        max_error = std::max(max_error, std::fabs(actual_y[j] - expected_y[j]));
    std::printf("gated delta state/output max error: %.8g\n", max_error);
    return max_error < 1e-5f ? 0 : 1;
}
