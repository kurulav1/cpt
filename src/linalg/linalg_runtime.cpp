#include "linalg/linalg.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace cpt::linalg {
namespace {

std::string join_device_ids(const std::vector<int>& device_ids) {
    if (device_ids.empty()) {
        return "auto";
    }

    std::ostringstream out;
    for (size_t i = 0; i < device_ids.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << device_ids[i];
    }
    return out.str();
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) {
        throw std::runtime_error("Workspace alignment must be positive.");
    }
    const size_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    const size_t padding = alignment - remainder;
    if (value > std::numeric_limits<size_t>::max() - padding) {
        throw std::runtime_error("Workspace alignment overflow.");
    }
    return value + padding;
}

void validate_runtime_options(const RuntimeOptions& options, const Topology& topology) {
    if (options.tensor_parallel_size <= 0) {
        throw std::runtime_error("Execution plan tensor_parallel_size must be positive.");
    }
    if (options.host_worker_count < 0) {
        throw std::runtime_error("Execution plan host_worker_count cannot be negative.");
    }
    if (options.distributed.world_size <= 0) {
        throw std::runtime_error("Execution plan distributed world_size must be positive.");
    }
    if (options.distributed.rank < 0 || options.distributed.rank >= options.distributed.world_size) {
        throw std::runtime_error("Execution plan distributed rank must be in [0, world_size).");
    }
    if (options.distributed.timeout_ms <= 0) {
        throw std::runtime_error("Execution plan distributed timeout_ms must be positive.");
    }
    if (options.distributed.world_size > 1 && options.distributed.sync_dir.empty()) {
        throw std::runtime_error("Execution plan distributed sync_dir is required when world_size > 1.");
    }
    if (!options.device_ids.empty() && static_cast<int>(options.device_ids.size()) < options.tensor_parallel_size) {
        throw std::runtime_error("Execution plan device_ids must include at least tensor_parallel_size entries.");
    }
    for (int device_id : options.device_ids) {
        if (device_id < 0 || device_id >= topology.device_count) {
            throw std::runtime_error("Execution plan contains an invalid CUDA device id: " + std::to_string(device_id));
        }
    }
}

void add_host_workers(ExecutionPlan& plan, int requested_count, int& next_worker_id) {
    int count = requested_count;
    if (count == 0) {
        const unsigned int hardware_threads = std::thread::hardware_concurrency();
        count = hardware_threads == 0 ? 1 : static_cast<int>(std::min<unsigned int>(hardware_threads, 4));
    }
    count = std::max(1, count);

    for (int worker = 0; worker < count; ++worker) {
        WorkerDescriptor descriptor;
        descriptor.id = next_worker_id++;
        descriptor.kind = WorkerKind::HostThread;
        descriptor.role = worker == 0 ? WorkerRole::Coordinator : WorkerRole::Compute;
        descriptor.name = worker == 0 ? "host-coordinator" : "host-worker-" + std::to_string(worker);
        plan.workers.push_back(std::move(descriptor));
    }
}

void add_cuda_workers(ExecutionPlan& plan, const RuntimeOptions& options, const Topology& topology, int& next_worker_id) {
    if (topology.device_count <= 0) {
        return;
    }

    std::vector<int> device_ids = options.device_ids;
    if (device_ids.empty()) {
        const int count = std::min(options.tensor_parallel_size, topology.device_count);
        for (int device = 0; device < count; ++device) {
            device_ids.push_back(device);
        }
    }

    for (int device_id : device_ids) {
        WorkerDescriptor descriptor;
        descriptor.id = next_worker_id++;
        descriptor.kind = WorkerKind::CudaDevice;
        descriptor.role = WorkerRole::Compute;
        descriptor.device_id = device_id;
        descriptor.name = "cuda-device-" + std::to_string(device_id);
        plan.workers.push_back(std::move(descriptor));
    }
}

void add_distributed_worker(ExecutionPlan& plan, const DistributedContext& distributed, int& next_worker_id) {
    if (distributed.world_size <= 1) {
        return;
    }

    WorkerDescriptor descriptor;
    descriptor.id = next_worker_id++;
    descriptor.kind = WorkerKind::DataParallelRank;
    descriptor.role = WorkerRole::Collective;
    descriptor.rank = distributed.rank;
    descriptor.name = "data-rank-" + std::to_string(distributed.rank);
    plan.workers.push_back(std::move(descriptor));
}

std::vector<int> planned_cuda_device_ids(const ExecutionPlan& plan) {
    std::vector<int> device_ids;
    for (const WorkerDescriptor& worker : plan.workers) {
        if (worker.kind == WorkerKind::CudaDevice) {
            device_ids.push_back(worker.device_id);
        }
    }
    std::sort(device_ids.begin(), device_ids.end());
    device_ids.erase(std::unique(device_ids.begin(), device_ids.end()), device_ids.end());
    return device_ids;
}

} // namespace

const char* math_policy_name(MathPolicy policy) {
    switch (policy) {
    case MathPolicy::Fp32Pedantic:
        return "fp32_pedantic";
    case MathPolicy::Tf32:
        return "tf32";
    case MathPolicy::Bf16:
        return "bf16";
    case MathPolicy::Fp16:
        return "fp16";
    }
    return "unknown";
}

const char* worker_kind_name(WorkerKind kind) {
    switch (kind) {
    case WorkerKind::HostThread:
        return "host_thread";
    case WorkerKind::CudaDevice:
        return "cuda_device";
    case WorkerKind::DataParallelRank:
        return "data_parallel_rank";
    }
    return "unknown";
}

const char* worker_role_name(WorkerRole role) {
    switch (role) {
    case WorkerRole::Coordinator:
        return "coordinator";
    case WorkerRole::Compute:
        return "compute";
    case WorkerRole::Collective:
        return "collective";
    }
    return "unknown";
}

std::vector<PluginDescriptor> available_plugins() {
    return {
        PluginDescriptor{"cuda_runtime", "device", "builtin", true},
        PluginDescriptor{"cublas_gemm", "matmul", "builtin", true},
        PluginDescriptor{"cuda_transformer_kernels", "kernel", "builtin", true},
        PluginDescriptor{"filesystem_collective", "collective", "builtin", true},
    };
}

ExecutionPlan build_execution_plan(const RuntimeOptions& options) {
    const Topology topology = query_topology();
    validate_runtime_options(options, topology);

    ExecutionPlan plan;
    plan.tensor_parallel_size = options.tensor_parallel_size;
    plan.device_count = topology.device_count;
    plan.math_policy = options.math_policy;
    plan.distributed = options.distributed;
    plan.plugins = available_plugins();

    int next_worker_id = 0;
    add_host_workers(plan, options.host_worker_count, next_worker_id);
    add_cuda_workers(plan, options, topology, next_worker_id);
    add_distributed_worker(plan, options.distributed, next_worker_id);
    return plan;
}

std::string execution_plan_summary(const ExecutionPlan& plan) {
    std::ostringstream out;
    out << "workers=" << plan.workers.size()
        << ", cuda_devices=" << plan.device_count
        << ", tensor_parallel=" << plan.tensor_parallel_size
        << ", data_parallel_rank=" << plan.distributed.rank << "/" << plan.distributed.world_size
        << ", collective=" << collective_backend_name(plan.distributed.collective_backend)
        << ", math=" << math_policy_name(plan.math_policy);

    std::vector<int> device_ids;
    for (const WorkerDescriptor& worker : plan.workers) {
        if (worker.kind == WorkerKind::CudaDevice) {
            device_ids.push_back(worker.device_id);
        }
    }
    out << ", plan_devices=" << join_device_ids(device_ids);
    return out.str();
}

WorkspaceArena::WorkspaceArena() = default;

WorkspaceArena::WorkspaceArena(int device_id)
    : device_id_(device_id) {
}

WorkspaceArena::WorkspaceArena(WorkspaceArena&& other) noexcept
    : device_id_(other.device_id_),
      data_(other.data_),
      capacity_(other.capacity_),
      offset_(other.offset_) {
    other.data_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

WorkspaceArena& WorkspaceArena::operator=(WorkspaceArena&& other) noexcept {
    if (this != &other) {
        release();
        device_id_ = other.device_id_;
        data_ = other.data_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        other.data_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

WorkspaceArena::~WorkspaceArena() {
    release();
}

int WorkspaceArena::device_id() const {
    return device_id_;
}

size_t WorkspaceArena::reserved_bytes() const {
    return capacity_;
}

size_t WorkspaceArena::used_bytes() const {
    return offset_;
}

void WorkspaceArena::reserve(size_t bytes) {
    if (bytes <= capacity_) {
        return;
    }
    void* new_data = nullptr;
    set_device(device_id_);
    device_malloc(&new_data, bytes);
    if (data_ != nullptr) {
        device_free(data_);
    }
    data_ = new_data;
    capacity_ = bytes;
    offset_ = 0;
}

Workspace WorkspaceArena::allocate(size_t bytes, size_t alignment) {
    if (bytes == 0) {
        return Workspace{nullptr, 0, device_id_};
    }
    const size_t aligned_offset = align_up(offset_, alignment);
    if (bytes > std::numeric_limits<size_t>::max() - aligned_offset) {
        throw std::runtime_error("Workspace allocation overflow.");
    }
    const size_t required = aligned_offset + bytes;
    if (required > capacity_) {
        const size_t doubled = capacity_ > (std::numeric_limits<size_t>::max() / 2) ?
            std::numeric_limits<size_t>::max() : capacity_ * 2;
        reserve(std::max(required, std::max<size_t>(doubled, 1 << 20)));
    }
    char* base = static_cast<char*>(data_);
    offset_ = required;
    return Workspace{base + aligned_offset, bytes, device_id_};
}

void WorkspaceArena::reset() {
    offset_ = 0;
}

void WorkspaceArena::release() {
    if (data_ != nullptr) {
        set_device(device_id_);
        device_free(data_);
        data_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

LinalgRuntime::LinalgRuntime(ExecutionPlan plan)
    : plan_(std::move(plan)) {
    const std::vector<int> device_ids = planned_cuda_device_ids(plan_);
    workspaces_.reserve(device_ids.size());
    streams_.reserve(device_ids.size());
    for (int device_id : device_ids) {
        workspaces_.emplace_back(device_id);
        streams_.push_back(create_stream(device_id));
    }
}

LinalgRuntime::LinalgRuntime(LinalgRuntime&& other) noexcept
    : plan_(std::move(other.plan_)),
      workspaces_(std::move(other.workspaces_)),
      streams_(std::move(other.streams_)) {
    other.streams_.clear();
}

LinalgRuntime& LinalgRuntime::operator=(LinalgRuntime&& other) noexcept {
    if (this != &other) {
        release_streams();
        plan_ = std::move(other.plan_);
        workspaces_ = std::move(other.workspaces_);
        streams_ = std::move(other.streams_);
        other.streams_.clear();
    }
    return *this;
}

LinalgRuntime::~LinalgRuntime() {
    release_streams();
}

const ExecutionPlan& LinalgRuntime::plan() const {
    return plan_;
}

const DistributedContext& LinalgRuntime::distributed() const {
    return plan_.distributed;
}

size_t LinalgRuntime::workspace_count() const {
    return workspaces_.size();
}

size_t LinalgRuntime::stream_count() const {
    return streams_.size();
}

WorkspaceArena& LinalgRuntime::workspace_for_device(int device_id) {
    for (WorkspaceArena& arena : workspaces_) {
        if (arena.device_id() == device_id) {
            return arena;
        }
    }
    throw std::runtime_error("No linalg workspace exists for CUDA device " + std::to_string(device_id));
}

const WorkspaceArena& LinalgRuntime::workspace_for_device(int device_id) const {
    for (const WorkspaceArena& arena : workspaces_) {
        if (arena.device_id() == device_id) {
            return arena;
        }
    }
    throw std::runtime_error("No linalg workspace exists for CUDA device " + std::to_string(device_id));
}

Stream& LinalgRuntime::stream_for_device(int device_id) {
    for (Stream& stream : streams_) {
        if (stream.device_id == device_id) {
            return stream;
        }
    }
    throw std::runtime_error("No linalg stream exists for CUDA device " + std::to_string(device_id));
}

const Stream& LinalgRuntime::stream_for_device(int device_id) const {
    for (const Stream& stream : streams_) {
        if (stream.device_id == device_id) {
            return stream;
        }
    }
    throw std::runtime_error("No linalg stream exists for CUDA device " + std::to_string(device_id));
}

WorkspaceArena& LinalgRuntime::default_workspace() {
    if (workspaces_.empty()) {
        throw std::runtime_error("No CUDA workspaces are available in this linalg runtime.");
    }
    return workspaces_.front();
}

Stream& LinalgRuntime::default_stream() {
    if (streams_.empty()) {
        throw std::runtime_error("No CUDA streams are available in this linalg runtime.");
    }
    return streams_.front();
}

void LinalgRuntime::reserve_all_workspaces(size_t bytes) {
    for (WorkspaceArena& arena : workspaces_) {
        arena.reserve(bytes);
    }
}

void LinalgRuntime::reset_workspaces() {
    for (WorkspaceArena& arena : workspaces_) {
        arena.reset();
    }
}

void LinalgRuntime::synchronize_streams() const {
    for (const Stream& stream : streams_) {
        synchronize_stream(stream);
    }
}

void LinalgRuntime::all_reduce_average(
    std::int64_t step,
    const std::vector<std::uint64_t>& tensor_sizes,
    const std::vector<float>& local_values,
    std::vector<float>& averaged_values) const {
    cpt::linalg::all_reduce_average(plan_.distributed, step, tensor_sizes, local_values, averaged_values);
}

void LinalgRuntime::release_streams() {
    for (Stream& stream : streams_) {
        destroy_stream(stream);
    }
    streams_.clear();
}

std::unique_ptr<LinalgRuntime> create_runtime(const ExecutionPlan& plan) {
    return std::make_unique<LinalgRuntime>(plan);
}

} // namespace cpt::linalg
