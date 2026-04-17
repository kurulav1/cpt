#include "linalg/linalg.h"

#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace cpt::linalg {
namespace {

void cuda_check(cudaError_t result, const char* file, int line) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA Error: %s %s:%d\n", cudaGetErrorString(result), file, line);
        std::abort();
    }
}

#define CPT_LINALG_CUDA_CHECK(x) cuda_check((x), __FILE__, __LINE__)

const char* cublas_status_name(cublasStatus_t status) {
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    }
    return "CUBLAS_STATUS_UNKNOWN";
}

void cublas_check(cublasStatus_t result, const char* file, int line) {
    if (result != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS Error: %s %s:%d\n", cublas_status_name(result), file, line);
        std::abort();
    }
}

#define CPT_LINALG_CUBLAS_CHECK(x) cublas_check((x), __FILE__, __LINE__)

class CublasHandle {
public:
    CublasHandle() {
        CPT_LINALG_CUBLAS_CHECK(cublasCreate(&handle_));
        CPT_LINALG_CUBLAS_CHECK(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
        CPT_LINALG_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    cublasHandle_t get() const {
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};

cublasHandle_t default_cublas_handle() {
    thread_local CublasHandle handle;
    return handle.get();
}

void require_valid_matmul_shape(int rows, int cols, int reduction) {
    if (rows <= 0 || cols <= 0 || reduction <= 0) {
        std::fprintf(
            stderr,
            "Invalid GEMM shape rows=%d cols=%d reduction=%d\n",
            rows,
            cols,
            reduction);
        std::abort();
    }
}

void run_cublas_gemm(
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    const float* a,
    int lda,
    const float* b,
    int ldb,
    float* out,
    int rows,
    int cols,
    int reduction) {
    require_valid_matmul_shape(rows, cols, reduction);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // The public API uses row-major matrices. cuBLAS uses column-major matrices,
    // so every row-major GEMM is issued as the equivalent transposed GEMM.
    CPT_LINALG_CUBLAS_CHECK(cublasSgemm(
        default_cublas_handle(),
        op_a,
        op_b,
        cols,
        rows,
        reduction,
        &alpha,
        a,
        lda,
        b,
        ldb,
        &beta,
        out,
        cols));
}

__global__ void softmax_kernel(float* data, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float max_val = -1e20f;
    float* row_data = data + row * cols;
    for (int col = 0; col < cols; ++col) {
        const float value = row_data[col];
        if (value > max_val) max_val = value;
    }

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float exp_val = expf(row_data[col] - max_val);
        sum += exp_val;
        row_data[col] = exp_val;
    }

    for (int col = 0; col < cols; ++col) {
        row_data[col] /= sum;
    }
}

__global__ void cross_entropy_loss_gradient_kernel(
    const float* logits,
    const int* targets,
    float* grad_logits,
    float* losses,
    int rows,
    int vocab_size,
    float gradient_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;

    const int target = targets[row];
    const int base = row * vocab_size;
    extern __shared__ float scratch[];

    if (target < 0 || target >= vocab_size) {
        for (int vocab = tid; vocab < vocab_size; vocab += blockDim.x) {
            grad_logits[base + vocab] = 0.0f;
        }
        if (tid == 0) {
            losses[row] = 0.0f;
        }
        return;
    }

    float thread_max = -3.402823466e+38F;
    for (int vocab = tid; vocab < vocab_size; vocab += blockDim.x) {
        thread_max = fmaxf(thread_max, logits[base + vocab]);
    }
    scratch[tid] = thread_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        }
        __syncthreads();
    }
    const float row_max = scratch[0];

    float thread_sum = 0.0f;
    for (int vocab = tid; vocab < vocab_size; vocab += blockDim.x) {
        thread_sum += expf(logits[base + vocab] - row_max);
    }
    scratch[tid] = thread_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    const float row_sum = scratch[0];

    for (int vocab = tid; vocab < vocab_size; vocab += blockDim.x) {
        float grad = expf(logits[base + vocab] - row_max) / row_sum;
        if (vocab == target) {
            grad -= 1.0f;
        }
        grad_logits[base + vocab] = grad * gradient_scale;
    }

    if (tid == 0) {
        losses[row] = logf(row_sum) + row_max - logits[base + target];
    }
}

__global__ void scale_kernel(float* data, int count, float scalar) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    data[idx] *= scalar;
}

__global__ void add_inplace_kernel(float* lhs, const float* rhs, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    lhs[idx] += rhs[idx];
}

__global__ void add_bias_inplace_kernel(float* data, const float* bias, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float* row_data = data + row * cols;
    for (int col = 0; col < cols; ++col) {
        row_data[col] += bias[col];
    }
}

__global__ void reduce_columns_kernel(const float* data, float* sums, int rows, int cols) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    if (col >= cols) return;

    extern __shared__ float scratch[];
    float sum = 0.0f;
    for (int row = tid; row < rows; row += blockDim.x) {
        sum += data[row * cols + col];
    }
    scratch[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sums[col] = scratch[0];
    }
}

__global__ void causal_attention_forward_kernel(
    const float* q,
    const float* k,
    const float* v,
    float* probabilities,
    float* output,
    int batch_size,
    int seq_len,
    int n_heads,
    int d_head,
    int d_model,
    float scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int rows = batch_size * n_heads * seq_len;
    if (row >= rows) return;

    const int pos = row % seq_len;
    const int head = (row / seq_len) % n_heads;
    const int batch = row / (seq_len * n_heads);
    const int token = batch * seq_len + pos;
    const int q_base = token * d_model + head * d_head;
    const size_t prob_base =
        (static_cast<size_t>(batch) * n_heads + head) * seq_len * seq_len + static_cast<size_t>(pos) * seq_len;

    extern __shared__ float scratch[];
    float thread_max = -3.402823466e+38F;
    for (int key_pos = tid; key_pos <= pos; key_pos += blockDim.x) {
        const int key_token = batch * seq_len + key_pos;
        const int k_base = key_token * d_model + head * d_head;
        float score = 0.0f;
        for (int dim = 0; dim < d_head; ++dim) {
            score += q[q_base + dim] * k[k_base + dim];
        }
        thread_max = fmaxf(thread_max, score * scale);
    }
    scratch[tid] = thread_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        }
        __syncthreads();
    }
    const float row_max = scratch[0];

    float thread_sum = 0.0f;
    for (int key_pos = tid; key_pos <= pos; key_pos += blockDim.x) {
        const int key_token = batch * seq_len + key_pos;
        const int k_base = key_token * d_model + head * d_head;
        float score = 0.0f;
        for (int dim = 0; dim < d_head; ++dim) {
            score += q[q_base + dim] * k[k_base + dim];
        }
        thread_sum += expf(score * scale - row_max);
    }
    scratch[tid] = thread_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    const float row_sum = scratch[0];

    for (int key_pos = tid; key_pos < seq_len; key_pos += blockDim.x) {
        float prob = 0.0f;
        if (key_pos <= pos) {
            const int key_token = batch * seq_len + key_pos;
            const int k_base = key_token * d_model + head * d_head;
            float score = 0.0f;
            for (int dim = 0; dim < d_head; ++dim) {
                score += q[q_base + dim] * k[k_base + dim];
            }
            prob = expf(score * scale - row_max) / row_sum;
        }
        probabilities[prob_base + key_pos] = prob;
    }

    for (int dim = tid; dim < d_head; dim += blockDim.x) {
        float sum = 0.0f;
        for (int key_pos = 0; key_pos <= pos; ++key_pos) {
            const int key_token = batch * seq_len + key_pos;
            const int v_base = key_token * d_model + head * d_head;
            sum += probabilities[prob_base + key_pos] * v[v_base + dim];
        }
        output[q_base + dim] = sum;
    }
}

__global__ void causal_attention_backward_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* probabilities,
    const float* grad_output,
    float* grad_q,
    float* grad_k,
    float* grad_v,
    int batch_size,
    int seq_len,
    int n_heads,
    int d_head,
    int d_model,
    float scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int rows = batch_size * n_heads * seq_len;
    if (row >= rows) return;

    const int pos = row % seq_len;
    const int head = (row / seq_len) % n_heads;
    const int batch = row / (seq_len * n_heads);
    const int token = batch * seq_len + pos;
    const int base = token * d_model + head * d_head;
    const size_t prob_base =
        (static_cast<size_t>(batch) * n_heads + head) * seq_len * seq_len + static_cast<size_t>(pos) * seq_len;

    extern __shared__ float scratch[];
    float thread_dot = 0.0f;
    for (int key_pos = tid; key_pos <= pos; key_pos += blockDim.x) {
        const int key_token = batch * seq_len + key_pos;
        const int v_base = key_token * d_model + head * d_head;
        float grad_prob = 0.0f;
        for (int dim = 0; dim < d_head; ++dim) {
            grad_prob += grad_output[base + dim] * v[v_base + dim];
        }
        thread_dot += grad_prob * probabilities[prob_base + key_pos];
    }
    scratch[tid] = thread_dot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    const float softmax_dot = scratch[0];

    for (int key_pos = tid; key_pos <= pos; key_pos += blockDim.x) {
        const int key_token = batch * seq_len + key_pos;
        const int key_base = key_token * d_model + head * d_head;
        float grad_prob = 0.0f;
        for (int dim = 0; dim < d_head; ++dim) {
            grad_prob += grad_output[base + dim] * v[key_base + dim];
        }
        const float grad_score = probabilities[prob_base + key_pos] * (grad_prob - softmax_dot) * scale;
        for (int dim = 0; dim < d_head; ++dim) {
            atomicAdd(&grad_v[key_base + dim], probabilities[prob_base + key_pos] * grad_output[base + dim]);
            atomicAdd(&grad_q[base + dim], grad_score * k[key_base + dim]);
            atomicAdd(&grad_k[key_base + dim], grad_score * q[base + dim]);
        }
    }
}

__global__ void layer_norm_kernel(
    const float* input,
    float* output,
    int rows,
    int cols,
    const float* gamma,
    const float* beta,
    float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float* row_data = input + row * cols;
    float mean = 0.0f;
    for (int col = 0; col < cols; ++col) {
        mean += row_data[col];
    }
    mean /= static_cast<float>(cols);

    float variance = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float diff = row_data[col] - mean;
        variance += diff * diff;
    }
    variance /= static_cast<float>(cols);

    const float inv_std = rsqrtf(variance + eps);
    float* row_out = output + row * cols;
    for (int col = 0; col < cols; ++col) {
        const float normalized = (row_data[col] - mean) * inv_std;
        row_out[col] = normalized * gamma[col] + beta[col];
    }
}

__global__ void gelu_kernel(float* data, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float x = data[idx];
    const float coeff = 0.044715f;
    const float x3 = x * x * x;
    const float inner = 0.7978845608f * (x + coeff * x3);
    data[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void gelu_forward_kernel(const float* input, float* output, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float x = input[idx];
    const float coeff = 0.044715f;
    const float x3 = x * x * x;
    const float inner = 0.7978845608f * (x + coeff * x3);
    output[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void gelu_backward_kernel(const float* input, const float* grad_output, float* grad_input, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float x = input[idx];
    const float x2 = x * x;
    const float x3 = x2 * x;
    const float inner = 0.7978845608f * (x + 0.044715f * x3);
    const float tanh_inner = tanhf(inner);
    const float sech2 = 1.0f - tanh_inner * tanh_inner;
    const float inner_derivative = 0.7978845608f * (1.0f + 3.0f * 0.044715f * x2);
    const float derivative = 0.5f * (1.0f + tanh_inner) + 0.5f * x * sech2 * inner_derivative;
    grad_input[idx] = grad_output[idx] * derivative;
}

int grid_1d(int count, int threads) {
    return (count + threads - 1) / threads;
}

} // namespace

Topology query_topology() {
    int count = 0;
    CPT_LINALG_CUDA_CHECK(cudaGetDeviceCount(&count));
    return Topology{count};
}

DeviceContext make_device_context(int device_id) {
    const Topology topology = query_topology();
    if (device_id < 0 || device_id >= topology.device_count) {
        std::fprintf(stderr, "Invalid CUDA device id %d for %d visible devices\n", device_id, topology.device_count);
        std::abort();
    }
    return DeviceContext{device_id};
}

void set_device(int device_id) {
    CPT_LINALG_CUDA_CHECK(cudaSetDevice(device_id));
}

int current_device() {
    int device = 0;
    CPT_LINALG_CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

void enable_peer_access_best_effort(const Topology& topology) {
    for (int source = 0; source < topology.device_count; ++source) {
        CPT_LINALG_CUDA_CHECK(cudaSetDevice(source));
        for (int target = 0; target < topology.device_count; ++target) {
            if (source == target) {
                continue;
            }
            int can_access = 0;
            CPT_LINALG_CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, source, target));
            if (can_access == 0) {
                continue;
            }
            const cudaError_t result = cudaDeviceEnablePeerAccess(target, 0);
            if (result == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                continue;
            }
            CPT_LINALG_CUDA_CHECK(result);
        }
    }
}

void device_malloc(void** ptr, size_t bytes) {
    CPT_LINALG_CUDA_CHECK(cudaMalloc(ptr, bytes));
}

void device_free(void* ptr) {
    if (ptr != nullptr) {
        CPT_LINALG_CUDA_CHECK(cudaFree(ptr));
    }
}

void copy_host_to_device(void* dst, const void* src, size_t bytes) {
    CPT_LINALG_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void copy_device_to_host(void* dst, const void* src, size_t bytes) {
    CPT_LINALG_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void zero_device(void* ptr, size_t bytes) {
    CPT_LINALG_CUDA_CHECK(cudaMemset(ptr, 0, bytes));
}

void matmul_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction) {
    // Row-major C = lhs(rows x reduction) * rhs(reduction x cols).
    // cuBLAS is column-major, so compute C^T = rhs^T * lhs^T in-place over the same buffers.
    run_cublas_gemm(CUBLAS_OP_N, CUBLAS_OP_N, rhs, cols, lhs, reduction, out, rows, cols, reduction);
}

void matmul_transpose_lhs_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction) {
    // Row-major C = lhs^T(rows x reduction) * rhs(reduction x cols).
    // Compute C^T = rhs^T * lhs using column-major views.
    run_cublas_gemm(CUBLAS_OP_N, CUBLAS_OP_T, rhs, cols, lhs, rows, out, rows, cols, reduction);
}

void matmul_transpose_rhs_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction) {
    // Row-major C = lhs(rows x reduction) * rhs^T(reduction x cols).
    // Compute C^T = rhs * lhs^T using column-major views.
    run_cublas_gemm(CUBLAS_OP_T, CUBLAS_OP_N, rhs, reduction, lhs, reduction, out, rows, cols, reduction);
}

const char* gemm_backend_name() {
    return "cuBLAS";
}

void cross_entropy_loss_gradient_device(
    const float* logits,
    const int* targets,
    float* grad_logits,
    float* losses,
    int rows,
    int vocab_size,
    float gradient_scale) {
    if (rows <= 0 || vocab_size <= 0) {
        std::fprintf(stderr, "Invalid cross entropy shape rows=%d vocab_size=%d\n", rows, vocab_size);
        std::abort();
    }
    constexpr int threads = 256;
    cross_entropy_loss_gradient_kernel<<<rows, threads, threads * sizeof(float)>>>(
        logits,
        targets,
        grad_logits,
        losses,
        rows,
        vocab_size,
        gradient_scale);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void softmax_device(float* data, int rows, int cols) {
    constexpr int threads = 256;
    softmax_kernel<<<grid_1d(rows, threads), threads>>>(data, rows, cols);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void scale_device(float* data, int count, float scalar) {
    constexpr int threads = 256;
    scale_kernel<<<grid_1d(count, threads), threads>>>(data, count, scalar);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void add_inplace_device(float* lhs, const float* rhs, int count) {
    constexpr int threads = 256;
    add_inplace_kernel<<<grid_1d(count, threads), threads>>>(lhs, rhs, count);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void add_bias_inplace_device(float* data, const float* bias, int rows, int cols) {
    constexpr int threads = 256;
    add_bias_inplace_kernel<<<grid_1d(rows, threads), threads>>>(data, bias, rows, cols);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void reduce_columns_device(const float* data, float* sums, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        std::fprintf(stderr, "Invalid column reduction shape rows=%d cols=%d\n", rows, cols);
        std::abort();
    }
    constexpr int threads = 256;
    reduce_columns_kernel<<<cols, threads, threads * sizeof(float)>>>(data, sums, rows, cols);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void causal_attention_forward_device(
    const float* q,
    const float* k,
    const float* v,
    float* probabilities,
    float* output,
    int batch_size,
    int seq_len,
    int n_heads,
    int d_head,
    float scale) {
    if (batch_size <= 0 || seq_len <= 0 || n_heads <= 0 || d_head <= 0) {
        std::fprintf(
            stderr,
            "Invalid causal attention shape batch=%d seq=%d heads=%d d_head=%d\n",
            batch_size,
            seq_len,
            n_heads,
            d_head);
        std::abort();
    }
    constexpr int threads = 256;
    const int rows = batch_size * n_heads * seq_len;
    const int d_model = n_heads * d_head;
    causal_attention_forward_kernel<<<rows, threads, threads * sizeof(float)>>>(
        q, k, v, probabilities, output, batch_size, seq_len, n_heads, d_head, d_model, scale);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void causal_attention_backward_device(
    const float* q,
    const float* k,
    const float* v,
    const float* probabilities,
    const float* grad_output,
    float* grad_q,
    float* grad_k,
    float* grad_v,
    int batch_size,
    int seq_len,
    int n_heads,
    int d_head,
    float scale) {
    if (batch_size <= 0 || seq_len <= 0 || n_heads <= 0 || d_head <= 0) {
        std::fprintf(
            stderr,
            "Invalid causal attention backward shape batch=%d seq=%d heads=%d d_head=%d\n",
            batch_size,
            seq_len,
            n_heads,
            d_head);
        std::abort();
    }
    const int d_model = n_heads * d_head;
    const size_t activation_bytes = static_cast<size_t>(batch_size) * seq_len * d_model * sizeof(float);
    zero_device(grad_q, activation_bytes);
    zero_device(grad_k, activation_bytes);
    zero_device(grad_v, activation_bytes);
    constexpr int threads = 256;
    const int rows = batch_size * n_heads * seq_len;
    causal_attention_backward_kernel<<<rows, threads, threads * sizeof(float)>>>(
        q, k, v, probabilities, grad_output, grad_q, grad_k, grad_v,
        batch_size, seq_len, n_heads, d_head, d_model, scale);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void layer_norm_device(
    const float* input,
    float* output,
    int rows,
    int cols,
    const float* gamma,
    const float* beta,
    float eps) {
    constexpr int threads = 256;
    layer_norm_kernel<<<grid_1d(rows, threads), threads>>>(input, output, rows, cols, gamma, beta, eps);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void gelu_forward_device(const float* input, float* output, int count) {
    constexpr int threads = 256;
    gelu_forward_kernel<<<grid_1d(count, threads), threads>>>(input, output, count);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void gelu_backward_device(const float* input, const float* grad_output, float* grad_input, int count) {
    constexpr int threads = 256;
    gelu_backward_kernel<<<grid_1d(count, threads), threads>>>(input, grad_output, grad_input, count);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

void gelu_device(float* data, int count) {
    constexpr int threads = 256;
    gelu_kernel<<<grid_1d(count, threads), threads>>>(data, count);
    CPT_LINALG_CUDA_CHECK(cudaGetLastError());
}

} // namespace cpt::linalg
