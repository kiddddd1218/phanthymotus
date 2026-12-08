#pragma once
#include <cstdio>
#include <cstring>
#include <ggml.h>
#define GGML_LOG_INFO(...)  std::fprintf(stderr, __VA_ARGS__)
#define GGML_LOG_WARN(...)  std::fprintf(stderr, __VA_ARGS__)
#define GGML_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
static inline void ggml_set_op_params_i32(struct ggml_tensor * t, uint32_t i, int32_t v) {
    std::memcpy((char *)t->op_params + i * sizeof(int32_t), &v, sizeof(int32_t));
}
