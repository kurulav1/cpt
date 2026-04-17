#ifndef CPT_LINALG_LINALG_H
#define CPT_LINALG_LINALG_H

#include <cstddef>
#include <type_traits>

namespace cpt::linalg {

enum class BackendKind {
    Cpu,
    Cuda,
};

enum class MathPolicy {
    Fp32Pedantic,
    Tf32,
    Bf16,
    Fp16,
};

enum class MatrixOperand {
    None,
    Transpose,
};

struct DeviceContext {
    int device_id = 0;
};

struct Stream {
    void* handle = nullptr;
};

template <typename T>
struct DeviceSpan {
    T* data = nullptr;
    size_t size = 0;
    int device_id = 0;
};

struct Workspace {
    void* data = nullptr;
    size_t bytes = 0;
    int device_id = 0;
};

struct Topology {
    int device_count = 0;
};

struct ExecutionPlan {
    int tensor_parallel_size = 1;
    int device_count = 1;
    MathPolicy math_policy = MathPolicy::Fp32Pedantic;
};

struct MatmulDescriptor {
    BackendKind backend = BackendKind::Cuda;
    MatrixOperand lhs = MatrixOperand::None;
    MatrixOperand rhs = MatrixOperand::None;
    int rows = 0;
    int cols = 0;
    int reduction = 0;
};

Topology query_topology();
DeviceContext make_device_context(int device_id);
void set_device(int device_id);
int current_device();
void enable_peer_access_best_effort(const Topology& topology);

void device_malloc(void** ptr, size_t bytes);
void device_free(void* ptr);
void copy_host_to_device(void* dst, const void* src, size_t bytes);
void copy_device_to_host(void* dst, const void* src, size_t bytes);
void zero_device(void* ptr, size_t bytes);

template <typename T>
class TypedDeviceBuffer {
public:
    static_assert(std::is_trivially_copyable<T>::value, "Device buffers require trivially copyable values.");

    TypedDeviceBuffer() = default;
    TypedDeviceBuffer(const TypedDeviceBuffer&) = delete;
    TypedDeviceBuffer& operator=(const TypedDeviceBuffer&) = delete;

    TypedDeviceBuffer(TypedDeviceBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    TypedDeviceBuffer& operator=(TypedDeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    ~TypedDeviceBuffer() {
        reset();
    }

    void resize(size_t size) {
        if (size == size_) {
            return;
        }
        reset();
        size_ = size;
        if (size_ > 0) {
            device_malloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T));
        }
    }

    void reset() {
        if (data_ != nullptr) {
            device_free(data_);
            data_ = nullptr;
        }
        size_ = 0;
    }

    T* data() {
        return data_;
    }

    const T* data() const {
        return data_;
    }

    size_t size() const {
        return size_;
    }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

using DeviceBuffer = TypedDeviceBuffer<float>;
using IntDeviceBuffer = TypedDeviceBuffer<int>;

void matmul_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction);
void matmul_transpose_lhs_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction);
void matmul_transpose_rhs_device(const float* lhs, const float* rhs, float* out, int rows, int cols, int reduction);
const char* gemm_backend_name();
void cross_entropy_loss_gradient_device(
    const float* logits,
    const int* targets,
    float* grad_logits,
    float* losses,
    int rows,
    int vocab_size,
    float gradient_scale);
void softmax_device(float* data, int rows, int cols);
void scale_device(float* data, int count, float scalar);
void add_inplace_device(float* lhs, const float* rhs, int count);
void add_bias_inplace_device(float* data, const float* bias, int rows, int cols);
void reduce_columns_device(const float* data, float* sums, int rows, int cols);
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
    float scale);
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
    float scale);
void layer_norm_device(const float* input, float* output, int rows, int cols, const float* gamma, const float* beta, float eps);
void gelu_forward_device(const float* input, float* output, int count);
void gelu_backward_device(const float* input, const float* grad_output, float* grad_input, int count);
void gelu_device(float* data, int count);

} // namespace cpt::linalg

#endif // CPT_LINALG_LINALG_H
