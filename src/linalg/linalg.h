#ifndef CPT_LINALG_LINALG_H
#define CPT_LINALG_LINALG_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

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

enum class CollectiveBackend {
    Filesystem,
};

enum class WorkerKind {
    HostThread,
    CudaDevice,
    DataParallelRank,
};

enum class WorkerRole {
    Coordinator,
    Compute,
    Collective,
};

struct DeviceContext {
    int device_id = 0;
};

struct Stream {
    void* handle = nullptr;
    int device_id = 0;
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

struct WorkerDescriptor {
    int id = 0;
    WorkerKind kind = WorkerKind::HostThread;
    WorkerRole role = WorkerRole::Compute;
    int device_id = -1;
    int rank = 0;
    std::string name;
};

struct PluginDescriptor {
    std::string name;
    std::string category;
    std::string version;
    bool available = true;
};

struct DistributedContext {
    int world_size = 1;
    int rank = 0;
    CollectiveBackend collective_backend = CollectiveBackend::Filesystem;
    std::string sync_dir;
    int timeout_ms = 300000;
};

struct RuntimeOptions {
    int tensor_parallel_size = 1;
    std::vector<int> device_ids;
    int host_worker_count = 0;
    MathPolicy math_policy = MathPolicy::Fp32Pedantic;
    DistributedContext distributed;
};

struct ExecutionPlan {
    int tensor_parallel_size = 1;
    int device_count = 1;
    MathPolicy math_policy = MathPolicy::Fp32Pedantic;
    DistributedContext distributed;
    std::vector<WorkerDescriptor> workers;
    std::vector<PluginDescriptor> plugins;
};

class WorkspaceArena {
public:
    WorkspaceArena();
    explicit WorkspaceArena(int device_id);
    WorkspaceArena(const WorkspaceArena&) = delete;
    WorkspaceArena& operator=(const WorkspaceArena&) = delete;
    WorkspaceArena(WorkspaceArena&& other) noexcept;
    WorkspaceArena& operator=(WorkspaceArena&& other) noexcept;
    ~WorkspaceArena();

    int device_id() const;
    size_t reserved_bytes() const;
    size_t used_bytes() const;
    void reserve(size_t bytes);
    Workspace allocate(size_t bytes, size_t alignment = 256);
    void reset();
    void release();

private:
    int device_id_ = 0;
    void* data_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

class LinalgRuntime {
public:
    explicit LinalgRuntime(ExecutionPlan plan);
    LinalgRuntime(const LinalgRuntime&) = delete;
    LinalgRuntime& operator=(const LinalgRuntime&) = delete;
    LinalgRuntime(LinalgRuntime&&) noexcept;
    LinalgRuntime& operator=(LinalgRuntime&&) noexcept;
    ~LinalgRuntime();

    const ExecutionPlan& plan() const;
    const DistributedContext& distributed() const;
    size_t workspace_count() const;
    size_t stream_count() const;
    WorkspaceArena& workspace_for_device(int device_id);
    const WorkspaceArena& workspace_for_device(int device_id) const;
    Stream& stream_for_device(int device_id);
    const Stream& stream_for_device(int device_id) const;
    WorkspaceArena& default_workspace();
    Stream& default_stream();
    void reserve_all_workspaces(size_t bytes);
    void reset_workspaces();
    void synchronize_streams() const;
    void all_reduce_average(
        std::int64_t step,
        const std::vector<std::uint64_t>& tensor_sizes,
        const std::vector<float>& local_values,
        std::vector<float>& averaged_values) const;

private:
    void release_streams();

    ExecutionPlan plan_;
    std::vector<WorkspaceArena> workspaces_;
    std::vector<Stream> streams_;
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
const char* math_policy_name(MathPolicy policy);
const char* worker_kind_name(WorkerKind kind);
const char* worker_role_name(WorkerRole role);
std::vector<PluginDescriptor> available_plugins();
ExecutionPlan build_execution_plan(const RuntimeOptions& options);
std::string execution_plan_summary(const ExecutionPlan& plan);
std::unique_ptr<LinalgRuntime> create_runtime(const ExecutionPlan& plan);
CollectiveBackend parse_collective_backend(const std::string& value);
const char* collective_backend_name(CollectiveBackend backend);
void all_reduce_average(
    const DistributedContext& context,
    std::int64_t step,
    const std::vector<std::uint64_t>& tensor_sizes,
    const std::vector<float>& local_values,
    std::vector<float>& averaged_values);

void device_malloc(void** ptr, size_t bytes);
void device_free(void* ptr);
Stream create_stream(int device_id);
void destroy_stream(Stream& stream);
void synchronize_stream(const Stream& stream);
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
void matmul_device_on_stream(
    const Stream& stream,
    const float* lhs,
    const float* rhs,
    float* out,
    int rows,
    int cols,
    int reduction);
void matmul_transpose_lhs_device_on_stream(
    const Stream& stream,
    const float* lhs,
    const float* rhs,
    float* out,
    int rows,
    int cols,
    int reduction);
void matmul_transpose_rhs_device_on_stream(
    const Stream& stream,
    const float* lhs,
    const float* rhs,
    float* out,
    int rows,
    int cols,
    int reduction);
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
void add_device(const float* lhs, const float* rhs, float* out, int count);
void add_inplace_device(float* lhs, const float* rhs, int count);
void add_bias_inplace_device(float* data, const float* bias, int rows, int cols);
void reduce_columns_device(const float* data, float* sums, int rows, int cols);
void embedding_forward_device(
    const int* token_ids,
    const float* token_embeddings,
    const float* pos_embeddings,
    float* output,
    int batch_size,
    int seq_len,
    int d_model);
void embedding_backward_device(
    const int* token_ids,
    const float* grad_output,
    float* grad_token_embeddings,
    float* grad_pos_embeddings,
    int batch_size,
    int vocab_size,
    int seq_len,
    int d_model);
void adamw_update_device(
    float* weights,
    float* first_moment,
    float* second_moment,
    const float* gradients,
    int* invalid_count,
    int count,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    std::int64_t step,
    bool apply_weight_decay);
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
void layer_norm_forward_device(
    const float* input,
    float* output,
    float* xhat,
    float* inv_std,
    int rows,
    int cols,
    const float* gamma,
    const float* beta,
    float eps);
void layer_norm_backward_device(
    const float* grad_output,
    const float* xhat,
    const float* inv_std,
    const float* gamma,
    float* grad_input,
    float* grad_gamma,
    float* grad_beta,
    int rows,
    int cols);
void layer_norm_device(const float* input, float* output, int rows, int cols, const float* gamma, const float* beta, float eps);
void gelu_forward_device(const float* input, float* output, int count);
void gelu_backward_device(const float* input, const float* grad_output, float* grad_input, int count);
void gelu_device(float* data, int count);

} // namespace cpt::linalg

#endif // CPT_LINALG_LINALG_H
