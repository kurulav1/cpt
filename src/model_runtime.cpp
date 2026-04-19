#include "model_runtime.h"
#include "linalg/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kSqrt2OverPi = 0.7978845608f;
constexpr float kGeluCoeff = 0.044715f;
constexpr std::uint32_t kCheckpointMagic = 0x54504343u;
constexpr std::uint32_t kCheckpointVersion = 3u;

const char* learning_rate_schedule_name(LearningRateSchedule schedule) {
    switch (schedule) {
    case LearningRateSchedule::Constant:
        return "constant";
    case LearningRateSchedule::WarmupCosine:
        return "warmup_cosine";
    }
    return "unknown";
}

void initialize_random(float* buffer, size_t size, float scale = 0.02f) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < size; ++i) {
        buffer[i] = dist(rng);
    }
}

void initialize_vector_random(std::vector<float>& values, float scale = 0.02f) {
    initialize_random(values.data(), values.size(), scale);
}

void initialize_vector_constant(std::vector<float>& values, float value) {
    std::fill(values.begin(), values.end(), value);
}

float gelu(float x) {
    const float x3 = x * x * x;
    const float inner = kSqrt2OverPi * (x + kGeluCoeff * x3);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

float gelu_derivative(float x) {
    const float x2 = x * x;
    const float x3 = x2 * x;
    const float inner = kSqrt2OverPi * (x + kGeluCoeff * x3);
    const float tanh_inner = std::tanh(inner);
    const float sech2 = 1.0f - tanh_inner * tanh_inner;
    const float inner_derivative = kSqrt2OverPi * (1.0f + 3.0f * kGeluCoeff * x2);
    return 0.5f * (1.0f + tanh_inner) + 0.5f * x * sech2 * inner_derivative;
}

void layer_norm_forward(
    const std::vector<float>& input,
    std::vector<float>& output,
    std::vector<float>& xhat,
    std::vector<float>& inv_std,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    int rows,
    int cols) {
    output.assign(static_cast<size_t>(rows) * cols, 0.0f);
    xhat.assign(static_cast<size_t>(rows) * cols, 0.0f);
    inv_std.assign(rows, 0.0f);

    for (int row = 0; row < rows; ++row) {
        const int base = row * cols;
        float mean = 0.0f;
        for (int col = 0; col < cols; ++col) {
            mean += input[base + col];
        }
        mean /= static_cast<float>(cols);

        float variance = 0.0f;
        for (int col = 0; col < cols; ++col) {
            const float diff = input[base + col] - mean;
            variance += diff * diff;
        }
        variance /= static_cast<float>(cols);

        const float inv = 1.0f / std::sqrt(variance + kLayerNormEps);
        inv_std[row] = inv;

        for (int col = 0; col < cols; ++col) {
            const float normalized = (input[base + col] - mean) * inv;
            xhat[base + col] = normalized;
            output[base + col] = normalized * gamma[col] + beta[col];
        }
    }
}

void layer_norm_backward(
    const std::vector<float>& grad_output,
    std::vector<float>& grad_input,
    const std::vector<float>& xhat,
    const std::vector<float>& inv_std,
    const std::vector<float>& gamma,
    std::vector<float>& grad_gamma,
    std::vector<float>& grad_beta,
    int rows,
    int cols) {
    grad_input.assign(static_cast<size_t>(rows) * cols, 0.0f);
    grad_gamma.assign(cols, 0.0f);
    grad_beta.assign(cols, 0.0f);

    for (int row = 0; row < rows; ++row) {
        const int base = row * cols;
        float sum_dxhat = 0.0f;
        float sum_dxhat_xhat = 0.0f;
        for (int col = 0; col < cols; ++col) {
            const float go = grad_output[base + col];
            grad_beta[col] += go;
            grad_gamma[col] += go * xhat[base + col];

            const float dxhat = go * gamma[col];
            sum_dxhat += dxhat;
            sum_dxhat_xhat += dxhat * xhat[base + col];
        }

        const float inv = inv_std[row] / static_cast<float>(cols);
        for (int col = 0; col < cols; ++col) {
            const float dxhat = grad_output[base + col] * gamma[col];
            grad_input[base + col] = inv * (
                static_cast<float>(cols) * dxhat -
                sum_dxhat -
                xhat[base + col] * sum_dxhat_xhat);
        }
    }
}

void apply_gradient(std::vector<float>& weights, const std::vector<float>& grads, float learning_rate) {
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] -= learning_rate * grads[i];
    }
}

void require_finite_value(float value, const std::string& context) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Non-finite value encountered in " + context);
    }
}

void require_finite_vector(const std::vector<float>& values, const std::string& name) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("Non-finite value encountered in " + name + " at index " + std::to_string(i));
        }
    }
}

size_t align_workspace_offset(size_t value, size_t alignment) {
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

cpt::linalg::WorkspaceArena* active_workspace_for(
    const TransformerConfig& config,
    cpt::linalg::LinalgRuntime* linalg_runtime) {
    if (linalg_runtime == nullptr || linalg_runtime->workspace_count() == 0) {
        return nullptr;
    }
    const int device_id = config.device_ids.empty() ? cpt::linalg::current_device() : config.device_ids.front();
    return &linalg_runtime->workspace_for_device(device_id);
}

const cpt::linalg::Stream* active_stream_for(
    const TransformerConfig& config,
    cpt::linalg::LinalgRuntime* linalg_runtime) {
    if (linalg_runtime == nullptr || linalg_runtime->stream_count() == 0) {
        return nullptr;
    }
    const int device_id = config.device_ids.empty() ? cpt::linalg::current_device() : config.device_ids.front();
    return &linalg_runtime->stream_for_device(device_id);
}

std::vector<size_t> build_float_workspace_offsets(
    const std::vector<size_t>& element_counts,
    size_t alignment,
    size_t& total_bytes) {
    std::vector<size_t> offsets;
    offsets.reserve(element_counts.size());
    size_t cursor = 0;
    for (size_t count : element_counts) {
        cursor = align_workspace_offset(cursor, alignment);
        offsets.push_back(cursor);
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw std::runtime_error("Workspace allocation size overflow.");
        }
        const size_t bytes = count * sizeof(float);
        if (cursor > std::numeric_limits<size_t>::max() - bytes) {
            throw std::runtime_error("Workspace allocation size overflow.");
        }
        cursor += bytes;
    }
    total_bytes = cursor;
    return offsets;
}

float* workspace_float_at(const cpt::linalg::Workspace& workspace, size_t offset) {
    char* bytes = static_cast<char*>(workspace.data);
    return reinterpret_cast<float*>(bytes + offset);
}

float compute_learning_rate(const TransformerConfig& config, int64_t step) {
    const float base_lr = config.learning_rate;
    if (step <= 0) {
        return (config.lr_schedule == LearningRateSchedule::WarmupCosine && config.warmup_steps > 0) ? 0.0f : base_lr;
    }

    switch (config.lr_schedule) {
    case LearningRateSchedule::Constant:
        return base_lr;
    case LearningRateSchedule::WarmupCosine:
        if (config.warmup_steps > 0 && step <= config.warmup_steps) {
            return base_lr * (static_cast<float>(step) / static_cast<float>(config.warmup_steps));
        }
        if (config.lr_decay_steps <= 0 || config.lr_decay_steps <= config.warmup_steps) {
            return base_lr;
        }
        if (step >= config.lr_decay_steps) {
            return config.min_learning_rate;
        }

        const float progress = static_cast<float>(step - config.warmup_steps) /
                               static_cast<float>(config.lr_decay_steps - config.warmup_steps);
        const float cosine = 0.5f * (1.0f + std::cos(progress * static_cast<float>(3.14159265358979323846)));
        return config.min_learning_rate + (base_lr - config.min_learning_rate) * cosine;
    }

    throw std::runtime_error("Unsupported learning rate schedule: " + std::string(learning_rate_schedule_name(config.lr_schedule)));
}

bool nearly_equal(float a, float b, float rel_tol = 1e-6f, float abs_tol = 1e-12f) {
    const float diff = std::fabs(a - b);
    if (diff <= abs_tol) {
        return true;
    }
    return diff <= rel_tol * std::max(std::fabs(a), std::fabs(b));
}

void adamw_update(
    std::vector<float>& weights,
    std::vector<float>& m,
    std::vector<float>& v,
    const std::vector<float>& grads,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    int64_t step,
    bool apply_weight_decay,
    const char* parameter_name) {
    const float bias_correction1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bias_correction2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    for (size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(grads[i])) {
            throw std::runtime_error("Non-finite gradient encountered while updating " + std::string(parameter_name));
        }
        const float grad = grads[i] + (apply_weight_decay ? weight_decay * weights[i] : 0.0f);
        m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
        v[i] = beta2 * v[i] + (1.0f - beta2) * grad * grad;
        const float m_hat = m[i] / bias_correction1;
        const float v_hat = v[i] / bias_correction2;
        weights[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
        if (!std::isfinite(weights[i])) {
            throw std::runtime_error("Non-finite weight encountered while updating " + std::string(parameter_name));
        }
    }
}

class AdamWDeviceUpdater {
public:
    AdamWDeviceUpdater() = default;
    AdamWDeviceUpdater(const AdamWDeviceUpdater&) = delete;
    AdamWDeviceUpdater& operator=(const AdamWDeviceUpdater&) = delete;

    void update(
        std::vector<float>& weights,
        std::vector<float>& m,
        std::vector<float>& v,
        const std::vector<float>& grads,
        float learning_rate,
        float beta1,
        float beta2,
        float epsilon,
        float weight_decay,
        int64_t step,
        bool apply_weight_decay,
        const char* parameter_name) {
        const size_t count = weights.size();
        if (m.size() != count || v.size() != count || grads.size() != count) {
            throw std::runtime_error("AdamW state size mismatch while updating " + std::string(parameter_name));
        }
        if (count == 0) {
            return;
        }
        if (count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("AdamW parameter too large for current CUDA kernel: " + std::string(parameter_name));
        }

        d_weights_.resize(count);
        d_m_.resize(count);
        d_v_.resize(count);
        d_grads_.resize(count);
        d_invalid_count_.resize(1);

        cpt::linalg::copy_host_to_device(d_weights_.data(), weights.data(), count * sizeof(float));
        cpt::linalg::copy_host_to_device(d_m_.data(), m.data(), count * sizeof(float));
        cpt::linalg::copy_host_to_device(d_v_.data(), v.data(), count * sizeof(float));
        cpt::linalg::copy_host_to_device(d_grads_.data(), grads.data(), count * sizeof(float));
        cpt::linalg::adamw_update_device(
            d_weights_.data(),
            d_m_.data(),
            d_v_.data(),
            d_grads_.data(),
            d_invalid_count_.data(),
            static_cast<int>(count),
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            step,
            apply_weight_decay);

        int invalid_count = 0;
        cpt::linalg::copy_device_to_host(&invalid_count, d_invalid_count_.data(), sizeof(int));
        if (invalid_count != 0) {
            throw std::runtime_error("Non-finite value encountered while updating " + std::string(parameter_name));
        }

        cpt::linalg::copy_device_to_host(weights.data(), d_weights_.data(), count * sizeof(float));
        cpt::linalg::copy_device_to_host(m.data(), d_m_.data(), count * sizeof(float));
        cpt::linalg::copy_device_to_host(v.data(), d_v_.data(), count * sizeof(float));
    }

private:
    cpt::linalg::DeviceBuffer d_weights_;
    cpt::linalg::DeviceBuffer d_m_;
    cpt::linalg::DeviceBuffer d_v_;
    cpt::linalg::DeviceBuffer d_grads_;
    cpt::linalg::IntDeviceBuffer d_invalid_count_;
};

void adamw_update_parameter(
    const TransformerConfig& config,
    AdamWDeviceUpdater& cuda_updater,
    std::vector<float>& weights,
    std::vector<float>& m,
    std::vector<float>& v,
    const std::vector<float>& grads,
    float learning_rate,
    int64_t step,
    bool apply_weight_decay,
    const char* parameter_name) {
    if (config.cuda_optimizer) {
        cuda_updater.update(
            weights,
            m,
            v,
            grads,
            learning_rate,
            config.adam_beta1,
            config.adam_beta2,
            config.adam_epsilon,
            config.weight_decay,
            step,
            apply_weight_decay,
            parameter_name);
        return;
    }

    adamw_update(
        weights,
        m,
        v,
        grads,
        learning_rate,
        config.adam_beta1,
        config.adam_beta2,
        config.adam_epsilon,
        config.weight_decay,
        step,
        apply_weight_decay,
        parameter_name);
}

template <typename T>
void write_binary(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void read_binary(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
}

void write_vector(std::ostream& out, const std::vector<float>& values) {
    const std::uint64_t size = static_cast<std::uint64_t>(values.size());
    write_binary(out, size);
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(size * sizeof(float)));
    }
}

void read_vector(std::istream& in, std::vector<float>& values) {
    std::uint64_t size = 0;
    read_binary(in, size);
    values.resize(static_cast<size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(size * sizeof(float)));
    }
}

void require_stream_ok(const std::ios& stream, const std::string& path) {
    if (!stream) {
        throw std::runtime_error("Checkpoint I/O failed: " + path);
    }
}

void zero_vector(std::vector<float>& values) {
    std::fill(values.begin(), values.end(), 0.0f);
}

void add_in_place(std::vector<float>& dst, const std::vector<float>& src) {
    if (dst.size() != src.size()) {
        throw std::runtime_error("Gradient accumulation size mismatch.");
    }
    for (size_t i = 0; i < dst.size(); ++i) {
        dst[i] += src[i];
    }
}

void scale_vector(std::vector<float>& values, float scale) {
    for (float& value : values) {
        value *= scale;
    }
}

void scale_gradients(const std::vector<std::vector<float>*>& grads, float scale) {
    for (std::vector<float>* grad : grads) {
        scale_vector(*grad, scale);
    }
}

std::vector<std::uint64_t> gradient_sizes(const std::vector<std::vector<float>*>& grads) {
    std::vector<std::uint64_t> sizes;
    sizes.reserve(grads.size());
    for (const std::vector<float>* grad : grads) {
        sizes.push_back(static_cast<std::uint64_t>(grad->size()));
    }
    return sizes;
}

std::uint64_t total_gradient_size(const std::vector<std::uint64_t>& sizes) {
    std::uint64_t total = 0;
    for (std::uint64_t size : sizes) {
        total += size;
    }
    return total;
}

std::vector<float> flatten_gradients(const std::vector<std::vector<float>*>& grads, std::uint64_t total_size) {
    std::vector<float> flat(static_cast<size_t>(total_size), 0.0f);
    size_t offset = 0;
    for (const std::vector<float>* grad : grads) {
        std::copy(grad->begin(), grad->end(), flat.begin() + static_cast<std::ptrdiff_t>(offset));
        offset += grad->size();
    }
    return flat;
}

void scatter_flattened_gradients(const std::vector<float>& flat, const std::vector<std::vector<float>*>& grads) {
    size_t offset = 0;
    for (std::vector<float>* grad : grads) {
        std::copy(
            flat.begin() + static_cast<std::ptrdiff_t>(offset),
            flat.begin() + static_cast<std::ptrdiff_t>(offset + grad->size()),
            grad->begin());
        offset += grad->size();
    }
}

void average_gradients_distributed(const TransformerConfig& config, int64_t optimizer_step, const std::vector<std::vector<float>*>& grads) {
    if (config.data_parallel_size <= 1) {
        return;
    }
    if (config.distributed_sync_dir.empty()) {
        throw std::runtime_error("data_parallel_size > 1 requires distributed_sync_dir.");
    }

    const std::vector<std::uint64_t> sizes = gradient_sizes(grads);
    const std::uint64_t total_size = total_gradient_size(sizes);
    std::vector<float> local_flat = flatten_gradients(grads, total_size);

    cpt::linalg::DistributedContext distributed_context;
    distributed_context.world_size = config.data_parallel_size;
    distributed_context.rank = config.data_parallel_rank;
    distributed_context.collective_backend = cpt::linalg::parse_collective_backend(config.collective_backend);
    distributed_context.sync_dir = config.distributed_sync_dir;
    distributed_context.timeout_ms = config.distributed_timeout_ms;

    std::vector<float> averaged;
    cpt::linalg::all_reduce_average(distributed_context, optimizer_step, sizes, local_flat, averaged);
    scatter_flattened_gradients(averaged, grads);
}

float clip_gradients_by_global_norm(const std::vector<std::vector<float>*>& grads, float max_norm) {
    if (max_norm <= 0.0f) {
        return 1.0f;
    }

    double sum_sq = 0.0;
    for (const std::vector<float>* grad : grads) {
        for (float value : *grad) {
            sum_sq += static_cast<double>(value) * value;
        }
    }

    const float norm = static_cast<float>(std::sqrt(sum_sq));
    require_finite_value(norm, "gradient clipping");
    if (norm <= max_norm || norm == 0.0f) {
        return 1.0f;
    }

    const float scale = max_norm / norm;
    for (std::vector<float>* grad : grads) {
        for (float& value : *grad) {
            value *= scale;
        }
    }
    return scale;
}

} // namespace

namespace {

class LearnedEmbeddingRuntime final : public IEmbeddingRuntime {
public:
    explicit LearnedEmbeddingRuntime(const TransformerConfig& config)
        : config_(config),
          token_embeddings_(static_cast<size_t>(config.vocab_size) * config.d_model, 0.0f),
          pos_embeddings_(static_cast<size_t>(config.seq_len) * config.d_model, 0.0f),
          grad_token_(token_embeddings_.size(), 0.0f),
          grad_pos_(pos_embeddings_.size(), 0.0f),
          token_m_(token_embeddings_.size(), 0.0f),
          token_v_(token_embeddings_.size(), 0.0f),
          pos_m_(pos_embeddings_.size(), 0.0f),
          pos_v_(pos_embeddings_.size(), 0.0f) {
    }

    void init_parameters() override {
        initialize_vector_random(token_embeddings_);
        initialize_vector_random(pos_embeddings_);
        device_weights_dirty_ = true;
    }

    void encode(const std::vector<int>& input_ids, std::vector<float>& output) override {
        validate_input_ids(input_ids);
        if (use_cuda()) {
            encode_cuda(input_ids, output);
            return;
        }
        encode_cpu(input_ids, output);
    }

    void zero_gradients() override {
        zero_vector(grad_token_);
        zero_vector(grad_pos_);
    }

    void backward(const std::vector<int>& input_ids, const std::vector<float>& grad_output) override {
        validate_input_ids(input_ids);
        if (use_cuda()) {
            backward_cuda(input_ids, grad_output);
            return;
        }
        backward_cpu(input_ids, grad_output);
    }

    void append_gradient_views(std::vector<std::vector<float>*>& grads) override {
        grads.push_back(&grad_token_);
        grads.push_back(&grad_pos_);
    }

    void apply_gradients(float learning_rate, int64_t step) override {
        adamw_update_parameter(
            config_, optimizer_, token_embeddings_, token_m_, token_v_, grad_token_, learning_rate, step, true, "token_embeddings");
        adamw_update_parameter(
            config_, optimizer_, pos_embeddings_, pos_m_, pos_v_, grad_pos_, learning_rate, step, false, "pos_embeddings");
        device_weights_dirty_ = true;
    }

    void save(std::ostream& out) const {
        write_vector(out, token_embeddings_);
        write_vector(out, pos_embeddings_);
        write_vector(out, token_m_);
        write_vector(out, token_v_);
        write_vector(out, pos_m_);
        write_vector(out, pos_v_);
    }

    void load(std::istream& in) {
        read_vector(in, token_embeddings_);
        read_vector(in, pos_embeddings_);
        read_vector(in, token_m_);
        read_vector(in, token_v_);
        read_vector(in, pos_m_);
        read_vector(in, pos_v_);
        device_weights_dirty_ = true;
    }

private:
    bool use_cuda() const {
        return config_.cuda_embeddings;
    }

    void validate_input_ids(const std::vector<int>& input_ids) const {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        if (input_ids.size() < static_cast<size_t>(batch_tokens)) {
            throw std::runtime_error("Embedding input is smaller than the configured batch shape.");
        }
        for (int idx = 0; idx < batch_tokens; ++idx) {
            const int token_id = input_ids[idx];
            if (token_id < 0 || token_id >= config_.vocab_size) {
                throw std::runtime_error("Token id out of range for embedding table.");
            }
        }
    }

    void encode_cpu(const std::vector<int>& input_ids, std::vector<float>& output) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const int seq_len = config_.seq_len;

        output.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        for (int batch = 0; batch < config_.batch_size; ++batch) {
            for (int pos = 0; pos < seq_len; ++pos) {
                const int token_index = batch * seq_len + pos;
                const int token_id = input_ids[token_index];
                const int token_offset = token_id * d_model;
                const int pos_offset = pos * d_model;
                const int base = token_index * d_model;
                for (int dim = 0; dim < d_model; ++dim) {
                    output[base + dim] =
                        token_embeddings_[token_offset + dim] +
                        pos_embeddings_[pos_offset + dim];
                }
            }
        }
    }

    void backward_cpu(const std::vector<int>& input_ids, const std::vector<float>& grad_output) {
        std::vector<float> grad_token(token_embeddings_.size(), 0.0f);
        std::vector<float> grad_pos(pos_embeddings_.size(), 0.0f);
        const int d_model = config_.d_model;
        const int seq_len = config_.seq_len;

        for (int batch = 0; batch < config_.batch_size; ++batch) {
            for (int pos = 0; pos < seq_len; ++pos) {
                const int token_index = batch * seq_len + pos;
                const int token_id = input_ids[token_index];
                const int token_offset = token_id * d_model;
                const int pos_offset = pos * d_model;
                const int base = token_index * d_model;
                for (int dim = 0; dim < d_model; ++dim) {
                    grad_token[token_offset + dim] += grad_output[base + dim];
                    grad_pos[pos_offset + dim] += grad_output[base + dim];
                }
            }
        }

        add_in_place(grad_token_, grad_token);
        add_in_place(grad_pos_, grad_pos);
    }

    void ensure_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * config_.d_model;

        d_input_ids_.resize(static_cast<size_t>(batch_tokens));
        d_token_embeddings_.resize(token_embeddings_.size());
        d_pos_embeddings_.resize(pos_embeddings_.size());
        d_output_.resize(activation_size);
        d_grad_output_.resize(activation_size);
        d_grad_token_scratch_.resize(token_embeddings_.size());
        d_grad_pos_scratch_.resize(pos_embeddings_.size());
    }

    void upload_weights_if_needed() {
        if (!device_weights_dirty_) {
            return;
        }
        ensure_device_buffers();
        cpt::linalg::copy_host_to_device(d_token_embeddings_.data(), token_embeddings_.data(), token_embeddings_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_pos_embeddings_.data(), pos_embeddings_.data(), pos_embeddings_.size() * sizeof(float));
        device_weights_dirty_ = false;
    }

    void upload_input_ids(const std::vector<int>& input_ids) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        cpt::linalg::copy_host_to_device(d_input_ids_.data(), input_ids.data(), static_cast<size_t>(batch_tokens) * sizeof(int));
    }

    void encode_cuda(const std::vector<int>& input_ids, std::vector<float>& output) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t output_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        output.assign(output_size, 0.0f);

        ensure_device_buffers();
        upload_weights_if_needed();
        upload_input_ids(input_ids);
        cpt::linalg::embedding_forward_device(
            d_input_ids_.data(),
            d_token_embeddings_.data(),
            d_pos_embeddings_.data(),
            d_output_.data(),
            config_.batch_size,
            config_.seq_len,
            config_.d_model);
        cpt::linalg::copy_device_to_host(output.data(), d_output_.data(), output.size() * sizeof(float));
    }

    void backward_cuda(const std::vector<int>& input_ids, const std::vector<float>& grad_output) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        if (grad_output.size() < activation_size) {
            throw std::runtime_error("Embedding gradient is smaller than the configured batch shape.");
        }

        ensure_device_buffers();
        upload_weights_if_needed();
        upload_input_ids(input_ids);
        cpt::linalg::copy_host_to_device(d_grad_output_.data(), grad_output.data(), activation_size * sizeof(float));
        cpt::linalg::embedding_backward_device(
            d_input_ids_.data(),
            d_grad_output_.data(),
            d_grad_token_scratch_.data(),
            d_grad_pos_scratch_.data(),
            config_.batch_size,
            config_.vocab_size,
            config_.seq_len,
            config_.d_model);

        embedding_grad_token_scratch_.assign(token_embeddings_.size(), 0.0f);
        embedding_grad_pos_scratch_.assign(pos_embeddings_.size(), 0.0f);
        cpt::linalg::copy_device_to_host(
            embedding_grad_token_scratch_.data(),
            d_grad_token_scratch_.data(),
            embedding_grad_token_scratch_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(
            embedding_grad_pos_scratch_.data(),
            d_grad_pos_scratch_.data(),
            embedding_grad_pos_scratch_.size() * sizeof(float));
        add_in_place(grad_token_, embedding_grad_token_scratch_);
        add_in_place(grad_pos_, embedding_grad_pos_scratch_);
    }

    const TransformerConfig& config_;
    std::vector<float> token_embeddings_;
    std::vector<float> pos_embeddings_;
    std::vector<float> grad_token_;
    std::vector<float> grad_pos_;
    std::vector<float> token_m_;
    std::vector<float> token_v_;
    std::vector<float> pos_m_;
    std::vector<float> pos_v_;
    cpt::linalg::IntDeviceBuffer d_input_ids_;
    cpt::linalg::DeviceBuffer d_token_embeddings_;
    cpt::linalg::DeviceBuffer d_pos_embeddings_;
    cpt::linalg::DeviceBuffer d_output_;
    cpt::linalg::DeviceBuffer d_grad_output_;
    cpt::linalg::DeviceBuffer d_grad_token_scratch_;
    cpt::linalg::DeviceBuffer d_grad_pos_scratch_;
    std::vector<float> embedding_grad_token_scratch_;
    std::vector<float> embedding_grad_pos_scratch_;
    AdamWDeviceUpdater optimizer_;
    bool device_weights_dirty_ = true;
};

class DecoderBlockRuntime final : public IBlockRuntime {
private:
    enum class LayerNormSlot {
        Ln1,
        Ln2,
    };

public:
    explicit DecoderBlockRuntime(const TransformerConfig& config, cpt::linalg::LinalgRuntime* linalg_runtime)
        : config_(config),
          linalg_runtime_(linalg_runtime) {
        const size_t d_model = static_cast<size_t>(config_.d_model);
        const size_t d_ff = static_cast<size_t>(config_.d_ff);
        const size_t n_heads = static_cast<size_t>(config_.n_heads);
        const size_t d_head = d_model / n_heads;

        wq_.assign(n_heads * d_model * d_head, 0.0f);
        wk_.assign(n_heads * d_model * d_head, 0.0f);
        wv_.assign(n_heads * d_model * d_head, 0.0f);
        wo_.assign(d_model * d_model, 0.0f);
        ffn_w1_.assign(d_model * d_ff, 0.0f);
        ffn_b1_.assign(d_ff, 0.0f);
        ffn_w2_.assign(d_ff * d_model, 0.0f);
        ffn_b2_.assign(d_model, 0.0f);
        ln1_scale_.assign(d_model, 1.0f);
        ln1_bias_.assign(d_model, 0.0f);
        ln2_scale_.assign(d_model, 1.0f);
        ln2_bias_.assign(d_model, 0.0f);

        grad_wq_.assign(wq_.size(), 0.0f);
        grad_wk_.assign(wk_.size(), 0.0f);
        grad_wv_.assign(wv_.size(), 0.0f);
        grad_wo_.assign(wo_.size(), 0.0f);
        grad_ffn_w1_.assign(ffn_w1_.size(), 0.0f);
        grad_ffn_b1_.assign(ffn_b1_.size(), 0.0f);
        grad_ffn_w2_.assign(ffn_w2_.size(), 0.0f);
        grad_ffn_b2_.assign(ffn_b2_.size(), 0.0f);
        grad_ln1_scale_.assign(ln1_scale_.size(), 0.0f);
        grad_ln1_bias_.assign(ln1_bias_.size(), 0.0f);
        grad_ln2_scale_.assign(ln2_scale_.size(), 0.0f);
        grad_ln2_bias_.assign(ln2_bias_.size(), 0.0f);

        wq_m_.assign(wq_.size(), 0.0f);
        wq_v_.assign(wq_.size(), 0.0f);
        wk_m_.assign(wk_.size(), 0.0f);
        wk_v_.assign(wk_.size(), 0.0f);
        wv_m_.assign(wv_.size(), 0.0f);
        wv_v_.assign(wv_.size(), 0.0f);
        wo_m_.assign(wo_.size(), 0.0f);
        wo_v_.assign(wo_.size(), 0.0f);
        ffn_w1_m_.assign(ffn_w1_.size(), 0.0f);
        ffn_w1_v_.assign(ffn_w1_.size(), 0.0f);
        ffn_b1_m_.assign(ffn_b1_.size(), 0.0f);
        ffn_b1_v_.assign(ffn_b1_.size(), 0.0f);
        ffn_w2_m_.assign(ffn_w2_.size(), 0.0f);
        ffn_w2_v_.assign(ffn_w2_.size(), 0.0f);
        ffn_b2_m_.assign(ffn_b2_.size(), 0.0f);
        ffn_b2_v_.assign(ffn_b2_.size(), 0.0f);
        ln1_scale_m_.assign(ln1_scale_.size(), 0.0f);
        ln1_scale_v_.assign(ln1_scale_.size(), 0.0f);
        ln1_bias_m_.assign(ln1_bias_.size(), 0.0f);
        ln1_bias_v_.assign(ln1_bias_.size(), 0.0f);
        ln2_scale_m_.assign(ln2_scale_.size(), 0.0f);
        ln2_scale_v_.assign(ln2_scale_.size(), 0.0f);
        ln2_bias_m_.assign(ln2_bias_.size(), 0.0f);
        ln2_bias_v_.assign(ln2_bias_.size(), 0.0f);
    }

    void init_parameters() override {
        initialize_vector_random(wq_);
        initialize_vector_random(wk_);
        initialize_vector_random(wv_);
        initialize_vector_random(wo_);
        initialize_vector_random(ffn_w1_);
        initialize_vector_random(ffn_w2_);
        initialize_vector_constant(ffn_b1_, 0.0f);
        initialize_vector_constant(ffn_b2_, 0.0f);
        initialize_vector_constant(ln1_scale_, 1.0f);
        initialize_vector_constant(ln2_scale_, 1.0f);
        initialize_vector_constant(ln1_bias_, 0.0f);
        initialize_vector_constant(ln2_bias_, 0.0f);
        ffn_device_weights_dirty_ = true;
        attention_output_device_weights_dirty_ = true;
        qkv_device_weights_dirty_ = true;
        layernorm_device_weights_dirty_ = true;
    }

    void forward(const std::vector<float>& input, std::vector<float>& output) override {
        const int batch_size = config_.batch_size;
        const int seq_len = config_.seq_len;
        const int batch_tokens = batch_size * seq_len;
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        const int n_heads = config_.n_heads;
        const int d_head = d_model / n_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));

        input_cache_ = input;
        q_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        k_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        v_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        attn_probs_.assign(static_cast<size_t>(batch_size) * n_heads * seq_len * seq_len, 0.0f);
        attn_concat_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        attn_linear_out_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        attn_residual_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        ln1_output_.clear();
        ln1_xhat_.clear();
        ln1_inv_std_.clear();
        ffn_pre_.assign(static_cast<size_t>(batch_tokens) * d_ff, 0.0f);
        ffn_act_.assign(static_cast<size_t>(batch_tokens) * d_ff, 0.0f);
        ffn_out_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        final_residual_.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        output_cache_.clear();
        ln2_xhat_.clear();
        ln2_inv_std_.clear();

        if (use_cuda_qkv()) {
            forward_qkv_cuda(batch_tokens);
        } else {
            forward_qkv_cpu(batch_tokens);
        }

        if (use_cuda_attention_core()) {
            forward_attention_core_cuda(scale);
        } else {
            forward_attention_core_cpu(scale);
        }

        if (use_cuda_attention_output()) {
            forward_attention_output_cuda(batch_tokens);
        } else {
            forward_attention_output_cpu(batch_tokens);
        }

        const bool attn_residual_on_device = can_compute_attention_residual_on_device();
        if (attn_residual_on_device) {
            compute_attention_residual_cuda();
        } else {
            for (size_t i = 0; i < attn_residual_.size(); ++i) {
                attn_residual_[i] = input_cache_[i] + attn_linear_out_[i];
            }
        }

        if (use_cuda_layernorm()) {
            if (attn_residual_on_device) {
                forward_layer_norm_cuda_from_device(d_ln1_input_norm_, ln1_output_, LayerNormSlot::Ln1);
            } else {
                forward_layer_norm_cuda(attn_residual_, ln1_output_, LayerNormSlot::Ln1);
            }
        } else {
            layer_norm_forward(attn_residual_, ln1_output_, ln1_xhat_, ln1_inv_std_, ln1_scale_, ln1_bias_, batch_tokens, d_model);
        }

        if (use_cuda_ffn()) {
            forward_ffn_cuda(batch_tokens);
        } else {
            forward_ffn_cpu(batch_tokens);
        }

        const bool final_residual_on_device = can_compute_final_residual_on_device();
        if (final_residual_on_device) {
            compute_final_residual_cuda();
        } else {
            for (size_t i = 0; i < final_residual_.size(); ++i) {
                final_residual_[i] = attn_residual_[i] + ffn_out_[i];
            }
        }

        if (use_cuda_layernorm()) {
            if (final_residual_on_device) {
                forward_layer_norm_cuda_from_device(d_ln2_input_norm_, output_cache_, LayerNormSlot::Ln2);
            } else {
                forward_layer_norm_cuda(final_residual_, output_cache_, LayerNormSlot::Ln2);
            }
        } else {
            layer_norm_forward(final_residual_, output_cache_, ln2_xhat_, ln2_inv_std_, ln2_scale_, ln2_bias_, batch_tokens, d_model);
        }
        output = output_cache_;
    }

    void zero_gradients() override {
        zero_vector(grad_wq_);
        zero_vector(grad_wk_);
        zero_vector(grad_wv_);
        zero_vector(grad_wo_);
        zero_vector(grad_ffn_w1_);
        zero_vector(grad_ffn_b1_);
        zero_vector(grad_ffn_w2_);
        zero_vector(grad_ffn_b2_);
        zero_vector(grad_ln1_scale_);
        zero_vector(grad_ln1_bias_);
        zero_vector(grad_ln2_scale_);
        zero_vector(grad_ln2_bias_);
    }

    void backward(const std::vector<float>& grad_output, std::vector<float>& grad_input) override {
        const int batch_size = config_.batch_size;
        const int seq_len = config_.seq_len;
        const int batch_tokens = batch_size * seq_len;
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        const int n_heads = config_.n_heads;
        const int d_head = d_model / n_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));

        std::vector<float> grad_ln2_input;
        std::vector<float> grad_ln2_scale;
        std::vector<float> grad_ln2_bias;
        if (use_cuda_layernorm()) {
            backward_layer_norm_cuda(grad_output, grad_ln2_input, grad_ln2_scale, grad_ln2_bias, LayerNormSlot::Ln2, false);
        } else {
            layer_norm_backward(
                grad_output,
                grad_ln2_input,
                ln2_xhat_,
                ln2_inv_std_,
                ln2_scale_,
                grad_ln2_scale,
                grad_ln2_bias,
                batch_tokens,
                d_model);
        }

        std::vector<float> grad_attn_residual = grad_ln2_input;
        std::vector<float> grad_ffn_out = grad_ln2_input;
        std::vector<float> grad_ln1_output(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        std::vector<float> grad_w2(ffn_w2_.size(), 0.0f);
        std::vector<float> grad_b2(ffn_b2_.size(), 0.0f);
        std::vector<float> grad_w1(ffn_w1_.size(), 0.0f);
        std::vector<float> grad_b1(ffn_b1_.size(), 0.0f);

        if (use_cuda_ffn()) {
            backward_ffn_cuda(grad_ffn_out, grad_ln1_output, grad_w1, grad_b1, grad_w2, grad_b2);
        } else {
            backward_ffn_cpu(grad_ffn_out, grad_ln1_output, grad_w1, grad_b1, grad_w2, grad_b2, batch_tokens);
        }

        std::vector<float> grad_ln1_input;
        std::vector<float> grad_ln1_scale;
        std::vector<float> grad_ln1_bias;
        if (use_cuda_layernorm()) {
            backward_layer_norm_cuda(
                grad_ln1_output,
                grad_ln1_input,
                grad_ln1_scale,
                grad_ln1_bias,
                LayerNormSlot::Ln1,
                use_cuda_ffn());
        } else {
            layer_norm_backward(
                grad_ln1_output,
                grad_ln1_input,
                ln1_xhat_,
                ln1_inv_std_,
                ln1_scale_,
                grad_ln1_scale,
                grad_ln1_bias,
                batch_tokens,
                d_model);
        }

        for (size_t i = 0; i < grad_attn_residual.size(); ++i) {
            grad_attn_residual[i] += grad_ln1_input[i];
        }

        grad_input = grad_attn_residual;
        std::vector<float> grad_attn_concat(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        std::vector<float> grad_wo(wo_.size(), 0.0f);
        if (use_cuda_attention_output()) {
            backward_attention_output_cuda(grad_attn_residual, grad_attn_concat, grad_wo);
        } else {
            backward_attention_output_cpu(grad_attn_residual, grad_attn_concat, grad_wo, batch_tokens);
        }

        std::vector<float> grad_q(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        std::vector<float> grad_k(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        std::vector<float> grad_v(static_cast<size_t>(batch_tokens) * d_model, 0.0f);
        if (use_cuda_attention_core()) {
            backward_attention_core_cuda(grad_attn_concat, grad_q, grad_k, grad_v, scale);
        } else {
            backward_attention_core_cpu(grad_attn_concat, grad_q, grad_k, grad_v, scale);
        }

        std::vector<float> grad_wq(wq_.size(), 0.0f);
        std::vector<float> grad_wk(wk_.size(), 0.0f);
        std::vector<float> grad_wv(wv_.size(), 0.0f);
        if (use_cuda_qkv()) {
            backward_qkv_cuda(grad_q, grad_k, grad_v, grad_input, grad_wq, grad_wk, grad_wv);
        } else {
            backward_qkv_cpu(grad_q, grad_k, grad_v, grad_input, grad_wq, grad_wk, grad_wv, batch_tokens);
        }

        add_in_place(grad_wq_, grad_wq);
        add_in_place(grad_wk_, grad_wk);
        add_in_place(grad_wv_, grad_wv);
        add_in_place(grad_wo_, grad_wo);
        add_in_place(grad_ffn_w1_, grad_w1);
        add_in_place(grad_ffn_w2_, grad_w2);
        add_in_place(grad_ln1_scale_, grad_ln1_scale);
        add_in_place(grad_ln1_bias_, grad_ln1_bias);
        add_in_place(grad_ln2_scale_, grad_ln2_scale);
        add_in_place(grad_ln2_bias_, grad_ln2_bias);
        if (config_.architecture.use_bias) {
            add_in_place(grad_ffn_b1_, grad_b1);
            add_in_place(grad_ffn_b2_, grad_b2);
        }
    }

    void append_gradient_views(std::vector<std::vector<float>*>& grads) override {
        grads.push_back(&grad_wq_);
        grads.push_back(&grad_wk_);
        grads.push_back(&grad_wv_);
        grads.push_back(&grad_wo_);
        grads.push_back(&grad_ffn_w1_);
        grads.push_back(&grad_ffn_w2_);
        grads.push_back(&grad_ln1_scale_);
        grads.push_back(&grad_ln1_bias_);
        grads.push_back(&grad_ln2_scale_);
        grads.push_back(&grad_ln2_bias_);
        if (config_.architecture.use_bias) {
            grads.push_back(&grad_ffn_b1_);
            grads.push_back(&grad_ffn_b2_);
        }
    }

    void apply_gradients(float learning_rate, int64_t step) override {
        adamw_update_parameter(config_, optimizer_, wq_, wq_m_, wq_v_, grad_wq_, learning_rate, step, true, "attention.wq");
        adamw_update_parameter(config_, optimizer_, wk_, wk_m_, wk_v_, grad_wk_, learning_rate, step, true, "attention.wk");
        adamw_update_parameter(config_, optimizer_, wv_, wv_m_, wv_v_, grad_wv_, learning_rate, step, true, "attention.wv");
        adamw_update_parameter(config_, optimizer_, wo_, wo_m_, wo_v_, grad_wo_, learning_rate, step, true, "attention.wo");
        adamw_update_parameter(config_, optimizer_, ffn_w1_, ffn_w1_m_, ffn_w1_v_, grad_ffn_w1_, learning_rate, step, true, "ffn.w1");
        adamw_update_parameter(config_, optimizer_, ffn_w2_, ffn_w2_m_, ffn_w2_v_, grad_ffn_w2_, learning_rate, step, true, "ffn.w2");
        adamw_update_parameter(config_, optimizer_, ln1_scale_, ln1_scale_m_, ln1_scale_v_, grad_ln1_scale_, learning_rate, step, false, "ln1.scale");
        adamw_update_parameter(config_, optimizer_, ln1_bias_, ln1_bias_m_, ln1_bias_v_, grad_ln1_bias_, learning_rate, step, false, "ln1.bias");
        adamw_update_parameter(config_, optimizer_, ln2_scale_, ln2_scale_m_, ln2_scale_v_, grad_ln2_scale_, learning_rate, step, false, "ln2.scale");
        adamw_update_parameter(config_, optimizer_, ln2_bias_, ln2_bias_m_, ln2_bias_v_, grad_ln2_bias_, learning_rate, step, false, "ln2.bias");
        if (config_.architecture.use_bias) {
            adamw_update_parameter(config_, optimizer_, ffn_b1_, ffn_b1_m_, ffn_b1_v_, grad_ffn_b1_, learning_rate, step, false, "ffn.b1");
            adamw_update_parameter(config_, optimizer_, ffn_b2_, ffn_b2_m_, ffn_b2_v_, grad_ffn_b2_, learning_rate, step, false, "ffn.b2");
        }
        ffn_device_weights_dirty_ = true;
        attention_output_device_weights_dirty_ = true;
        qkv_device_weights_dirty_ = true;
        layernorm_device_weights_dirty_ = true;
    }

    void save(std::ostream& out) const {
        write_vector(out, wq_); write_vector(out, wk_); write_vector(out, wv_); write_vector(out, wo_);
        write_vector(out, ffn_w1_); write_vector(out, ffn_b1_); write_vector(out, ffn_w2_); write_vector(out, ffn_b2_);
        write_vector(out, ln1_scale_); write_vector(out, ln1_bias_); write_vector(out, ln2_scale_); write_vector(out, ln2_bias_);
        write_vector(out, wq_m_); write_vector(out, wq_v_); write_vector(out, wk_m_); write_vector(out, wk_v_);
        write_vector(out, wv_m_); write_vector(out, wv_v_); write_vector(out, wo_m_); write_vector(out, wo_v_);
        write_vector(out, ffn_w1_m_); write_vector(out, ffn_w1_v_); write_vector(out, ffn_b1_m_); write_vector(out, ffn_b1_v_);
        write_vector(out, ffn_w2_m_); write_vector(out, ffn_w2_v_); write_vector(out, ffn_b2_m_); write_vector(out, ffn_b2_v_);
        write_vector(out, ln1_scale_m_); write_vector(out, ln1_scale_v_); write_vector(out, ln1_bias_m_); write_vector(out, ln1_bias_v_);
        write_vector(out, ln2_scale_m_); write_vector(out, ln2_scale_v_); write_vector(out, ln2_bias_m_); write_vector(out, ln2_bias_v_);
    }

    void load(std::istream& in) {
        read_vector(in, wq_); read_vector(in, wk_); read_vector(in, wv_); read_vector(in, wo_);
        read_vector(in, ffn_w1_); read_vector(in, ffn_b1_); read_vector(in, ffn_w2_); read_vector(in, ffn_b2_);
        read_vector(in, ln1_scale_); read_vector(in, ln1_bias_); read_vector(in, ln2_scale_); read_vector(in, ln2_bias_);
        read_vector(in, wq_m_); read_vector(in, wq_v_); read_vector(in, wk_m_); read_vector(in, wk_v_);
        read_vector(in, wv_m_); read_vector(in, wv_v_); read_vector(in, wo_m_); read_vector(in, wo_v_);
        read_vector(in, ffn_w1_m_); read_vector(in, ffn_w1_v_); read_vector(in, ffn_b1_m_); read_vector(in, ffn_b1_v_);
        read_vector(in, ffn_w2_m_); read_vector(in, ffn_w2_v_); read_vector(in, ffn_b2_m_); read_vector(in, ffn_b2_v_);
        read_vector(in, ln1_scale_m_); read_vector(in, ln1_scale_v_); read_vector(in, ln1_bias_m_); read_vector(in, ln1_bias_v_);
        read_vector(in, ln2_scale_m_); read_vector(in, ln2_scale_v_); read_vector(in, ln2_bias_m_); read_vector(in, ln2_bias_v_);
        ffn_device_weights_dirty_ = true;
        attention_output_device_weights_dirty_ = true;
        qkv_device_weights_dirty_ = true;
        layernorm_device_weights_dirty_ = true;
    }

private:
    bool use_cuda_qkv() const {
        return config_.cuda_qkv;
    }

    bool use_cuda_attention_core() const {
        return config_.cuda_attention_core;
    }

    bool use_cuda_attention_output() const {
        return config_.cuda_attention_output;
    }

    bool use_cuda_ffn() const {
        return config_.cuda_ffn;
    }

    bool use_cuda_layernorm() const {
        return config_.cuda_layernorm;
    }

    bool can_compute_attention_residual_on_device() const {
        return use_cuda_qkv() && use_cuda_attention_output() && use_cuda_layernorm();
    }

    bool can_compute_final_residual_on_device() const {
        return use_cuda_ffn() && use_cuda_layernorm();
    }

    cpt::linalg::WorkspaceArena* active_workspace() const {
        return active_workspace_for(config_, linalg_runtime_);
    }

    const cpt::linalg::Stream* active_stream() const {
        return active_stream_for(config_, linalg_runtime_);
    }

    int activation_count() const {
        return config_.batch_size * config_.seq_len * config_.d_model;
    }

    void ensure_layernorm_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        const size_t parameter_size = static_cast<size_t>(config_.d_model);

        d_ln1_input_norm_.resize(activation_size);
        d_ln1_output_.resize(activation_size);
        d_ln1_xhat_.resize(activation_size);
        d_ln1_inv_std_.resize(static_cast<size_t>(batch_tokens));
        d_ln1_scale_.resize(parameter_size);
        d_ln1_bias_.resize(parameter_size);
        d_grad_ln1_output_.resize(activation_size);
        d_grad_ln1_input_norm_.resize(activation_size);
        d_grad_ln1_scale_.resize(parameter_size);
        d_grad_ln1_bias_.resize(parameter_size);

        d_ln2_input_norm_.resize(activation_size);
        d_ln2_output_.resize(activation_size);
        d_ln2_xhat_.resize(activation_size);
        d_ln2_inv_std_.resize(static_cast<size_t>(batch_tokens));
        d_ln2_scale_.resize(parameter_size);
        d_ln2_bias_.resize(parameter_size);
        d_grad_ln2_output_norm_.resize(activation_size);
        d_grad_ln2_input_norm_.resize(activation_size);
        d_grad_ln2_scale_.resize(parameter_size);
        d_grad_ln2_bias_.resize(parameter_size);
    }

    void upload_layernorm_weights_if_needed() {
        if (!layernorm_device_weights_dirty_) {
            return;
        }
        ensure_layernorm_device_buffers();
        cpt::linalg::copy_host_to_device(d_ln1_scale_.data(), ln1_scale_.data(), ln1_scale_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_ln1_bias_.data(), ln1_bias_.data(), ln1_bias_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_ln2_scale_.data(), ln2_scale_.data(), ln2_scale_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_ln2_bias_.data(), ln2_bias_.data(), ln2_bias_.size() * sizeof(float));
        layernorm_device_weights_dirty_ = false;
    }

    void compute_attention_residual_cuda() {
        ensure_layernorm_device_buffers();
        cpt::linalg::add_device(
            d_input_cache_.data(),
            d_attn_linear_out_.data(),
            d_ln1_input_norm_.data(),
            activation_count());
    }

    void compute_final_residual_cuda() {
        ensure_layernorm_device_buffers();
        cpt::linalg::add_device(
            d_ln1_input_norm_.data(),
            d_ffn_out_.data(),
            d_ln2_input_norm_.data(),
            activation_count());
    }

    void forward_layer_norm_cuda(
        const std::vector<float>& input,
        std::vector<float>& output,
        LayerNormSlot slot) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        output.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);

        ensure_layernorm_device_buffers();
        upload_layernorm_weights_if_needed();

        cpt::linalg::DeviceBuffer& d_input = (slot == LayerNormSlot::Ln1) ? d_ln1_input_norm_ : d_ln2_input_norm_;
        cpt::linalg::DeviceBuffer& d_output = (slot == LayerNormSlot::Ln1) ? d_ln1_output_ : d_ln2_output_;
        cpt::linalg::DeviceBuffer& d_xhat = (slot == LayerNormSlot::Ln1) ? d_ln1_xhat_ : d_ln2_xhat_;
        cpt::linalg::DeviceBuffer& d_inv_std = (slot == LayerNormSlot::Ln1) ? d_ln1_inv_std_ : d_ln2_inv_std_;
        cpt::linalg::DeviceBuffer& d_scale = (slot == LayerNormSlot::Ln1) ? d_ln1_scale_ : d_ln2_scale_;
        cpt::linalg::DeviceBuffer& d_bias = (slot == LayerNormSlot::Ln1) ? d_ln1_bias_ : d_ln2_bias_;

        cpt::linalg::copy_host_to_device(d_input.data(), input.data(), input.size() * sizeof(float));
        cpt::linalg::layer_norm_forward_device(
            d_input.data(),
            d_output.data(),
            d_xhat.data(),
            d_inv_std.data(),
            batch_tokens,
            d_model,
            d_scale.data(),
            d_bias.data(),
            kLayerNormEps);
        cpt::linalg::copy_device_to_host(output.data(), d_output.data(), output.size() * sizeof(float));
    }

    void forward_layer_norm_cuda_from_device(
        cpt::linalg::DeviceBuffer& d_input,
        std::vector<float>& output,
        LayerNormSlot slot) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        output.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);

        ensure_layernorm_device_buffers();
        upload_layernorm_weights_if_needed();

        cpt::linalg::DeviceBuffer& d_output = (slot == LayerNormSlot::Ln1) ? d_ln1_output_ : d_ln2_output_;
        cpt::linalg::DeviceBuffer& d_xhat = (slot == LayerNormSlot::Ln1) ? d_ln1_xhat_ : d_ln2_xhat_;
        cpt::linalg::DeviceBuffer& d_inv_std = (slot == LayerNormSlot::Ln1) ? d_ln1_inv_std_ : d_ln2_inv_std_;
        cpt::linalg::DeviceBuffer& d_scale = (slot == LayerNormSlot::Ln1) ? d_ln1_scale_ : d_ln2_scale_;
        cpt::linalg::DeviceBuffer& d_bias = (slot == LayerNormSlot::Ln1) ? d_ln1_bias_ : d_ln2_bias_;

        cpt::linalg::layer_norm_forward_device(
            d_input.data(),
            d_output.data(),
            d_xhat.data(),
            d_inv_std.data(),
            batch_tokens,
            d_model,
            d_scale.data(),
            d_bias.data(),
            kLayerNormEps);
        cpt::linalg::copy_device_to_host(output.data(), d_output.data(), output.size() * sizeof(float));
    }

    void backward_layer_norm_cuda(
        const std::vector<float>& grad_output,
        std::vector<float>& grad_input,
        std::vector<float>& grad_scale,
        std::vector<float>& grad_bias,
        LayerNormSlot slot,
        bool grad_output_already_on_device) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * d_model;

        grad_input.assign(activation_size, 0.0f);
        grad_scale.assign(static_cast<size_t>(d_model), 0.0f);
        grad_bias.assign(static_cast<size_t>(d_model), 0.0f);

        ensure_layernorm_device_buffers();
        upload_layernorm_weights_if_needed();

        cpt::linalg::DeviceBuffer& d_grad_output =
            (slot == LayerNormSlot::Ln1) ? d_grad_ln1_output_ : d_grad_ln2_output_norm_;
        cpt::linalg::DeviceBuffer& d_grad_input =
            (slot == LayerNormSlot::Ln1) ? d_grad_ln1_input_norm_ : d_grad_ln2_input_norm_;
        cpt::linalg::DeviceBuffer& d_xhat = (slot == LayerNormSlot::Ln1) ? d_ln1_xhat_ : d_ln2_xhat_;
        cpt::linalg::DeviceBuffer& d_inv_std = (slot == LayerNormSlot::Ln1) ? d_ln1_inv_std_ : d_ln2_inv_std_;
        cpt::linalg::DeviceBuffer& d_scale = (slot == LayerNormSlot::Ln1) ? d_ln1_scale_ : d_ln2_scale_;
        cpt::linalg::DeviceBuffer& d_grad_scale = (slot == LayerNormSlot::Ln1) ? d_grad_ln1_scale_ : d_grad_ln2_scale_;
        cpt::linalg::DeviceBuffer& d_grad_bias = (slot == LayerNormSlot::Ln1) ? d_grad_ln1_bias_ : d_grad_ln2_bias_;

        if (!grad_output_already_on_device) {
            cpt::linalg::copy_host_to_device(d_grad_output.data(), grad_output.data(), grad_output.size() * sizeof(float));
        }
        cpt::linalg::layer_norm_backward_device(
            d_grad_output.data(),
            d_xhat.data(),
            d_inv_std.data(),
            d_scale.data(),
            d_grad_input.data(),
            d_grad_scale.data(),
            d_grad_bias.data(),
            batch_tokens,
            d_model);
        cpt::linalg::copy_device_to_host(grad_input.data(), d_grad_input.data(), grad_input.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_scale.data(), d_grad_scale.data(), grad_scale.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_bias.data(), d_grad_bias.data(), grad_bias.size() * sizeof(float));
    }

    void ensure_attention_core_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        d_q_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_k_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_v_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_attn_probs_core_.resize(
            static_cast<size_t>(config_.batch_size) * config_.n_heads * config_.seq_len * config_.seq_len);
        d_attn_concat_core_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_grad_attn_concat_core_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_grad_q_core_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_grad_k_core_.resize(static_cast<size_t>(batch_tokens) * d_model);
        d_grad_v_core_.resize(static_cast<size_t>(batch_tokens) * d_model);
    }

    void upload_qkv_activations_for_attention_if_needed() {
        if (use_cuda_qkv()) {
            return;
        }
        cpt::linalg::copy_host_to_device(d_q_.data(), q_.data(), q_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_k_.data(), k_.data(), k_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_v_.data(), v_.data(), v_.size() * sizeof(float));
    }

    void forward_attention_core_cpu(float scale) {
        const int batch_size = config_.batch_size;
        const int seq_len = config_.seq_len;
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;

        std::vector<float> score_buffer(seq_len, 0.0f);
        for (int batch = 0; batch < batch_size; ++batch) {
            for (int head = 0; head < config_.n_heads; ++head) {
                for (int pos = 0; pos < seq_len; ++pos) {
                    const int token = batch * seq_len + pos;
                    const int head_base = token * d_model + head * d_head;
                    float max_score = -1e30f;

                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        const int key_token = batch * seq_len + key_pos;
                        const int key_base = key_token * d_model + head * d_head;
                        float score = 0.0f;
                        for (int dim = 0; dim < d_head; ++dim) {
                            score += q_[head_base + dim] * k_[key_base + dim];
                        }
                        score *= scale;
                        score_buffer[key_pos] = score;
                        max_score = std::max(max_score, score);
                    }

                    float sum_exp = 0.0f;
                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        const float ex = std::exp(score_buffer[key_pos] - max_score);
                        score_buffer[key_pos] = ex;
                        sum_exp += ex;
                    }

                    const size_t prob_row_base = (static_cast<size_t>(batch) * config_.n_heads + head) * seq_len * seq_len +
                                                 static_cast<size_t>(pos) * seq_len;
                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        const float prob = score_buffer[key_pos] / sum_exp;
                        attn_probs_[prob_row_base + key_pos] = prob;
                        const int key_token = batch * seq_len + key_pos;
                        const int key_base = key_token * d_model + head * d_head;
                        for (int dim = 0; dim < d_head; ++dim) {
                            attn_concat_[head_base + dim] += prob * v_[key_base + dim];
                        }
                    }
                }
            }
        }
    }

    void forward_attention_core_cuda(float scale) {
        ensure_attention_core_device_buffers();
        upload_qkv_activations_for_attention_if_needed();
        cpt::linalg::causal_attention_forward_device(
            d_q_.data(),
            d_k_.data(),
            d_v_.data(),
            d_attn_probs_core_.data(),
            d_attn_concat_core_.data(),
            config_.batch_size,
            config_.seq_len,
            config_.n_heads,
            config_.d_model / config_.n_heads,
            scale);
        cpt::linalg::copy_device_to_host(attn_probs_.data(), d_attn_probs_core_.data(), attn_probs_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(attn_concat_.data(), d_attn_concat_core_.data(), attn_concat_.size() * sizeof(float));
    }

    void backward_attention_core_cpu(
        const std::vector<float>& grad_attn_concat,
        std::vector<float>& grad_q,
        std::vector<float>& grad_k,
        std::vector<float>& grad_v,
        float scale) const {
        const int batch_size = config_.batch_size;
        const int seq_len = config_.seq_len;
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;
        std::vector<float> grad_score_buffer(seq_len, 0.0f);
        std::vector<float> grad_prob_buffer(seq_len, 0.0f);

        for (int batch = 0; batch < batch_size; ++batch) {
            for (int head = 0; head < config_.n_heads; ++head) {
                for (int pos = 0; pos < seq_len; ++pos) {
                    const int token = batch * seq_len + pos;
                    const int head_base = token * d_model + head * d_head;
                    const size_t prob_row_base = (static_cast<size_t>(batch) * config_.n_heads + head) * seq_len * seq_len +
                                                 static_cast<size_t>(pos) * seq_len;

                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        const int key_token = batch * seq_len + key_pos;
                        const int key_base = key_token * d_model + head * d_head;
                        float grad_prob = 0.0f;
                        for (int dim = 0; dim < d_head; ++dim) {
                            grad_prob += grad_attn_concat[head_base + dim] * v_[key_base + dim];
                            grad_v[key_base + dim] += attn_probs_[prob_row_base + key_pos] * grad_attn_concat[head_base + dim];
                        }
                        grad_prob_buffer[key_pos] = grad_prob;
                    }

                    float softmax_dot = 0.0f;
                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        softmax_dot += grad_prob_buffer[key_pos] * attn_probs_[prob_row_base + key_pos];
                    }

                    for (int key_pos = 0; key_pos <= pos; ++key_pos) {
                        grad_score_buffer[key_pos] =
                            attn_probs_[prob_row_base + key_pos] * (grad_prob_buffer[key_pos] - softmax_dot);
                        const int key_token = batch * seq_len + key_pos;
                        const int key_base = key_token * d_model + head * d_head;
                        for (int dim = 0; dim < d_head; ++dim) {
                            grad_q[head_base + dim] += grad_score_buffer[key_pos] * k_[key_base + dim] * scale;
                            grad_k[key_base + dim] += grad_score_buffer[key_pos] * q_[head_base + dim] * scale;
                        }
                    }
                }
            }
        }
    }

    void backward_attention_core_cuda(
        const std::vector<float>& grad_attn_concat,
        std::vector<float>& grad_q,
        std::vector<float>& grad_k,
        std::vector<float>& grad_v,
        float scale) {
        ensure_attention_core_device_buffers();
        upload_qkv_activations_for_attention_if_needed();
        cpt::linalg::copy_host_to_device(
            d_grad_attn_concat_core_.data(), grad_attn_concat.data(), grad_attn_concat.size() * sizeof(float));
        cpt::linalg::causal_attention_backward_device(
            d_q_.data(),
            d_k_.data(),
            d_v_.data(),
            d_attn_probs_core_.data(),
            d_grad_attn_concat_core_.data(),
            d_grad_q_core_.data(),
            d_grad_k_core_.data(),
            d_grad_v_core_.data(),
            config_.batch_size,
            config_.seq_len,
            config_.n_heads,
            config_.d_model / config_.n_heads,
            scale);
        cpt::linalg::copy_device_to_host(grad_q.data(), d_grad_q_core_.data(), grad_q.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_k.data(), d_grad_k_core_.data(), grad_k.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_v.data(), d_grad_v_core_.data(), grad_v.size() * sizeof(float));
    }

    void pack_qkv_weight_for_gemm(const std::vector<float>& packed_weight, std::vector<float>& row_major_weight) const {
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;
        row_major_weight.assign(static_cast<size_t>(d_model) * d_model, 0.0f);
        for (int head = 0; head < config_.n_heads; ++head) {
            for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                for (int out_dim = 0; out_dim < d_head; ++out_dim) {
                    const size_t packed_idx = (static_cast<size_t>(head) * d_model + in_dim) * d_head + out_dim;
                    const int col = head * d_head + out_dim;
                    row_major_weight[static_cast<size_t>(in_dim) * d_model + col] = packed_weight[packed_idx];
                }
            }
        }
    }

    void unpack_qkv_weight_gradient(const std::vector<float>& row_major_gradient, std::vector<float>& packed_gradient) const {
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;
        packed_gradient.assign(static_cast<size_t>(config_.n_heads) * d_model * d_head, 0.0f);
        for (int head = 0; head < config_.n_heads; ++head) {
            for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                for (int out_dim = 0; out_dim < d_head; ++out_dim) {
                    const size_t packed_idx = (static_cast<size_t>(head) * d_model + in_dim) * d_head + out_dim;
                    const int col = head * d_head + out_dim;
                    packed_gradient[packed_idx] = row_major_gradient[static_cast<size_t>(in_dim) * d_model + col];
                }
            }
        }
    }

    void ensure_qkv_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        const size_t weight_size = static_cast<size_t>(config_.d_model) * config_.d_model;
        d_input_cache_.resize(activation_size);
        d_wq_row_.resize(weight_size);
        d_wk_row_.resize(weight_size);
        d_wv_row_.resize(weight_size);
        d_q_.resize(activation_size);
        d_k_.resize(activation_size);
        d_v_.resize(activation_size);
    }

    void ensure_persistent_qkv_backward_scratch() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t activation_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        const size_t weight_size = static_cast<size_t>(config_.d_model) * config_.d_model;
        d_grad_q_.resize(activation_size);
        d_grad_k_.resize(activation_size);
        d_grad_v_.resize(activation_size);
        d_grad_wq_row_.resize(weight_size);
        d_grad_wk_row_.resize(weight_size);
        d_grad_wv_row_.resize(weight_size);
        d_grad_input_qkv_.resize(activation_size);
        d_grad_input_scratch_.resize(activation_size);
    }

    void upload_qkv_weights_if_needed() {
        if (!qkv_device_weights_dirty_) {
            return;
        }
        pack_qkv_weight_for_gemm(wq_, qkv_weight_row_scratch_);
        cpt::linalg::copy_host_to_device(d_wq_row_.data(), qkv_weight_row_scratch_.data(), qkv_weight_row_scratch_.size() * sizeof(float));
        pack_qkv_weight_for_gemm(wk_, qkv_weight_row_scratch_);
        cpt::linalg::copy_host_to_device(d_wk_row_.data(), qkv_weight_row_scratch_.data(), qkv_weight_row_scratch_.size() * sizeof(float));
        pack_qkv_weight_for_gemm(wv_, qkv_weight_row_scratch_);
        cpt::linalg::copy_host_to_device(d_wv_row_.data(), qkv_weight_row_scratch_.data(), qkv_weight_row_scratch_.size() * sizeof(float));
        qkv_device_weights_dirty_ = false;
    }

    void forward_qkv_cpu(int batch_tokens) {
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;
        for (int token = 0; token < batch_tokens; ++token) {
            const int input_base = token * d_model;
            for (int head = 0; head < config_.n_heads; ++head) {
                const int head_base = input_base + head * d_head;
                for (int out_dim = 0; out_dim < d_head; ++out_dim) {
                    float q_sum = 0.0f;
                    float k_sum = 0.0f;
                    float v_sum = 0.0f;
                    for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                        const float x = input_cache_[input_base + in_dim];
                        const size_t weight_idx = (static_cast<size_t>(head) * d_model + in_dim) * d_head + out_dim;
                        q_sum += x * wq_[weight_idx];
                        k_sum += x * wk_[weight_idx];
                        v_sum += x * wv_[weight_idx];
                    }
                    q_[head_base + out_dim] = q_sum;
                    k_[head_base + out_dim] = k_sum;
                    v_[head_base + out_dim] = v_sum;
                }
            }
        }
    }

    void forward_qkv_cuda(int batch_tokens) {
        const int d_model = config_.d_model;
        ensure_qkv_device_buffers();
        upload_qkv_weights_if_needed();
        cpt::linalg::copy_host_to_device(d_input_cache_.data(), input_cache_.data(), input_cache_.size() * sizeof(float));
        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_device_on_stream(*stream, d_input_cache_.data(), d_wq_row_.data(), d_q_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::matmul_device_on_stream(*stream, d_input_cache_.data(), d_wk_row_.data(), d_k_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::matmul_device_on_stream(*stream, d_input_cache_.data(), d_wv_row_.data(), d_v_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_device(d_input_cache_.data(), d_wq_row_.data(), d_q_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::matmul_device(d_input_cache_.data(), d_wk_row_.data(), d_k_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::matmul_device(d_input_cache_.data(), d_wv_row_.data(), d_v_.data(), batch_tokens, d_model, d_model);
        }
        cpt::linalg::copy_device_to_host(q_.data(), d_q_.data(), q_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(k_.data(), d_k_.data(), k_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(v_.data(), d_v_.data(), v_.size() * sizeof(float));
    }

    void backward_qkv_cpu(
        const std::vector<float>& grad_q,
        const std::vector<float>& grad_k,
        const std::vector<float>& grad_v,
        std::vector<float>& grad_input,
        std::vector<float>& grad_wq,
        std::vector<float>& grad_wk,
        std::vector<float>& grad_wv,
        int batch_tokens) const {
        const int d_model = config_.d_model;
        const int d_head = d_model / config_.n_heads;
        for (int token = 0; token < batch_tokens; ++token) {
            const int input_base = token * d_model;
            for (int head = 0; head < config_.n_heads; ++head) {
                const int head_base = input_base + head * d_head;
                for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                    const float x = input_cache_[input_base + in_dim];
                    float grad_input_q = 0.0f;
                    float grad_input_k = 0.0f;
                    float grad_input_v = 0.0f;
                    for (int out_dim = 0; out_dim < d_head; ++out_dim) {
                        const size_t weight_idx = (static_cast<size_t>(head) * d_model + in_dim) * d_head + out_dim;
                        grad_wq[weight_idx] += x * grad_q[head_base + out_dim];
                        grad_wk[weight_idx] += x * grad_k[head_base + out_dim];
                        grad_wv[weight_idx] += x * grad_v[head_base + out_dim];
                        grad_input_q += grad_q[head_base + out_dim] * wq_[weight_idx];
                        grad_input_k += grad_k[head_base + out_dim] * wk_[weight_idx];
                        grad_input_v += grad_v[head_base + out_dim] * wv_[weight_idx];
                    }
                    grad_input[input_base + in_dim] += grad_input_q + grad_input_k + grad_input_v;
                }
            }
        }
    }

    void copy_and_unpack_qkv_gradient(const float* device_gradient, std::vector<float>& packed_gradient) {
        qkv_grad_row_scratch_.resize(static_cast<size_t>(config_.d_model) * config_.d_model);
        cpt::linalg::copy_device_to_host(
            qkv_grad_row_scratch_.data(), device_gradient, qkv_grad_row_scratch_.size() * sizeof(float));
        unpack_qkv_weight_gradient(qkv_grad_row_scratch_, packed_gradient);
    }

    void backward_qkv_cuda(
        const std::vector<float>& grad_q,
        const std::vector<float>& grad_k,
        const std::vector<float>& grad_v,
        std::vector<float>& grad_input,
        std::vector<float>& grad_wq,
        std::vector<float>& grad_wk,
        std::vector<float>& grad_wv) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        ensure_qkv_device_buffers();
        upload_qkv_weights_if_needed();

        float* grad_q_device = nullptr;
        float* grad_k_device = nullptr;
        float* grad_v_device = nullptr;
        float* grad_wq_device = nullptr;
        float* grad_wk_device = nullptr;
        float* grad_wv_device = nullptr;
        float* grad_input_device = nullptr;
        float* grad_input_scratch_device = nullptr;
        cpt::linalg::WorkspaceArena* arena = active_workspace();
        if (arena != nullptr) {
            constexpr size_t kWorkspaceAlignment = 256;
            const size_t activation_size = static_cast<size_t>(batch_tokens) * d_model;
            const size_t weight_size = static_cast<size_t>(d_model) * d_model;
            size_t scratch_bytes = 0;
            const std::vector<size_t> offsets = build_float_workspace_offsets(
                {
                    activation_size,
                    activation_size,
                    activation_size,
                    weight_size,
                    weight_size,
                    weight_size,
                    activation_size,
                    activation_size,
                },
                kWorkspaceAlignment,
                scratch_bytes);
            cpt::linalg::Workspace scratch = arena->allocate(scratch_bytes, kWorkspaceAlignment);
            grad_q_device = workspace_float_at(scratch, offsets[0]);
            grad_k_device = workspace_float_at(scratch, offsets[1]);
            grad_v_device = workspace_float_at(scratch, offsets[2]);
            grad_wq_device = workspace_float_at(scratch, offsets[3]);
            grad_wk_device = workspace_float_at(scratch, offsets[4]);
            grad_wv_device = workspace_float_at(scratch, offsets[5]);
            grad_input_device = workspace_float_at(scratch, offsets[6]);
            grad_input_scratch_device = workspace_float_at(scratch, offsets[7]);
        } else {
            ensure_persistent_qkv_backward_scratch();
            grad_q_device = d_grad_q_.data();
            grad_k_device = d_grad_k_.data();
            grad_v_device = d_grad_v_.data();
            grad_wq_device = d_grad_wq_row_.data();
            grad_wk_device = d_grad_wk_row_.data();
            grad_wv_device = d_grad_wv_row_.data();
            grad_input_device = d_grad_input_qkv_.data();
            grad_input_scratch_device = d_grad_input_scratch_.data();
        }

        cpt::linalg::copy_host_to_device(grad_q_device, grad_q.data(), grad_q.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(grad_k_device, grad_k.data(), grad_k.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(grad_v_device, grad_v.data(), grad_v.size() * sizeof(float));

        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_input_cache_.data(), grad_q_device, grad_wq_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_input_cache_.data(), grad_k_device, grad_wk_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_input_cache_.data(), grad_v_device, grad_wv_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_q_device, d_wq_row_.data(), grad_input_device, batch_tokens, d_model, d_model);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_k_device, d_wk_row_.data(), grad_input_scratch_device, batch_tokens, d_model, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_lhs_device(
                d_input_cache_.data(), grad_q_device, grad_wq_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_lhs_device(
                d_input_cache_.data(), grad_k_device, grad_wk_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_lhs_device(
                d_input_cache_.data(), grad_v_device, grad_wv_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device(
                grad_q_device, d_wq_row_.data(), grad_input_device, batch_tokens, d_model, d_model);
            cpt::linalg::matmul_transpose_rhs_device(
                grad_k_device, d_wk_row_.data(), grad_input_scratch_device, batch_tokens, d_model, d_model);
        }
        cpt::linalg::add_inplace_device(grad_input_device, grad_input_scratch_device, static_cast<int>(grad_input.size()));
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_v_device, d_wv_row_.data(), grad_input_scratch_device, batch_tokens, d_model, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_rhs_device(
                grad_v_device, d_wv_row_.data(), grad_input_scratch_device, batch_tokens, d_model, d_model);
        }
        cpt::linalg::add_inplace_device(grad_input_device, grad_input_scratch_device, static_cast<int>(grad_input.size()));

        copy_and_unpack_qkv_gradient(grad_wq_device, grad_wq);
        copy_and_unpack_qkv_gradient(grad_wk_device, grad_wk);
        copy_and_unpack_qkv_gradient(grad_wv_device, grad_wv);
        qkv_grad_input_scratch_.resize(grad_input.size());
        cpt::linalg::copy_device_to_host(
            qkv_grad_input_scratch_.data(), grad_input_device, qkv_grad_input_scratch_.size() * sizeof(float));
        for (size_t i = 0; i < grad_input.size(); ++i) {
            grad_input[i] += qkv_grad_input_scratch_[i];
        }
    }

    void ensure_attention_output_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        d_attn_concat_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_wo_.resize(wo_.size());
        d_attn_linear_out_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
    }

    void ensure_persistent_attention_output_backward_scratch() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        d_grad_attn_residual_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_grad_attn_concat_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_grad_wo_.resize(wo_.size());
    }

    void upload_attention_output_weights_if_needed() {
        if (!attention_output_device_weights_dirty_) {
            return;
        }
        cpt::linalg::copy_host_to_device(d_wo_.data(), wo_.data(), wo_.size() * sizeof(float));
        attention_output_device_weights_dirty_ = false;
    }

    void forward_attention_output_cpu(int batch_tokens) {
        const int d_model = config_.d_model;
        for (int token = 0; token < batch_tokens; ++token) {
            const int base = token * d_model;
            for (int out_dim = 0; out_dim < d_model; ++out_dim) {
                float sum = 0.0f;
                for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                    sum += attn_concat_[base + in_dim] * wo_[static_cast<size_t>(in_dim) * d_model + out_dim];
                }
                attn_linear_out_[base + out_dim] = sum;
            }
        }
    }

    void forward_attention_output_cuda(int batch_tokens) {
        const int d_model = config_.d_model;
        ensure_attention_output_device_buffers();
        upload_attention_output_weights_if_needed();
        cpt::linalg::copy_host_to_device(d_attn_concat_.data(), attn_concat_.data(), attn_concat_.size() * sizeof(float));
        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_device_on_stream(
                *stream, d_attn_concat_.data(), d_wo_.data(), d_attn_linear_out_.data(), batch_tokens, d_model, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_device(
                d_attn_concat_.data(), d_wo_.data(), d_attn_linear_out_.data(), batch_tokens, d_model, d_model);
        }
        if (!can_compute_attention_residual_on_device()) {
            cpt::linalg::copy_device_to_host(
                attn_linear_out_.data(), d_attn_linear_out_.data(), attn_linear_out_.size() * sizeof(float));
        }
    }

    void backward_attention_output_cpu(
        const std::vector<float>& grad_attn_residual,
        std::vector<float>& grad_attn_concat,
        std::vector<float>& grad_wo,
        int batch_tokens) const {
        const int d_model = config_.d_model;
        for (int token = 0; token < batch_tokens; ++token) {
            const int base = token * d_model;
            for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                float sum = 0.0f;
                for (int out_dim = 0; out_dim < d_model; ++out_dim) {
                    grad_wo[static_cast<size_t>(in_dim) * d_model + out_dim] +=
                        attn_concat_[base + in_dim] * grad_attn_residual[base + out_dim];
                    sum += grad_attn_residual[base + out_dim] * wo_[static_cast<size_t>(in_dim) * d_model + out_dim];
                }
                grad_attn_concat[base + in_dim] = sum;
            }
        }
    }

    void backward_attention_output_cuda(
        const std::vector<float>& grad_attn_residual,
        std::vector<float>& grad_attn_concat,
        std::vector<float>& grad_wo) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        ensure_attention_output_device_buffers();
        upload_attention_output_weights_if_needed();

        float* grad_attn_residual_device = nullptr;
        float* grad_attn_concat_device = nullptr;
        float* grad_wo_device = nullptr;
        cpt::linalg::WorkspaceArena* arena = active_workspace();
        if (arena != nullptr) {
            constexpr size_t kWorkspaceAlignment = 256;
            const size_t activation_size = static_cast<size_t>(batch_tokens) * d_model;
            const size_t weight_size = wo_.size();
            size_t scratch_bytes = 0;
            const std::vector<size_t> offsets = build_float_workspace_offsets(
                {activation_size, activation_size, weight_size},
                kWorkspaceAlignment,
                scratch_bytes);
            cpt::linalg::Workspace scratch = arena->allocate(scratch_bytes, kWorkspaceAlignment);
            grad_attn_residual_device = workspace_float_at(scratch, offsets[0]);
            grad_attn_concat_device = workspace_float_at(scratch, offsets[1]);
            grad_wo_device = workspace_float_at(scratch, offsets[2]);
        } else {
            ensure_persistent_attention_output_backward_scratch();
            grad_attn_residual_device = d_grad_attn_residual_.data();
            grad_attn_concat_device = d_grad_attn_concat_.data();
            grad_wo_device = d_grad_wo_.data();
        }

        cpt::linalg::copy_host_to_device(grad_attn_residual_device, grad_attn_residual.data(), grad_attn_residual.size() * sizeof(float));
        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_attn_concat_.data(), grad_attn_residual_device, grad_wo_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_attn_residual_device, d_wo_.data(), grad_attn_concat_device, batch_tokens, d_model, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_lhs_device(
                d_attn_concat_.data(), grad_attn_residual_device, grad_wo_device, d_model, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device(
                grad_attn_residual_device, d_wo_.data(), grad_attn_concat_device, batch_tokens, d_model, d_model);
        }
        cpt::linalg::copy_device_to_host(grad_wo.data(), grad_wo_device, grad_wo.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_attn_concat.data(), grad_attn_concat_device, grad_attn_concat.size() * sizeof(float));
    }

    void ensure_ffn_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        d_ln1_output_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_ffn_w1_.resize(ffn_w1_.size());
        d_ffn_b1_.resize(ffn_b1_.size());
        d_ffn_w2_.resize(ffn_w2_.size());
        d_ffn_b2_.resize(ffn_b2_.size());
        d_ffn_pre_.resize(static_cast<size_t>(batch_tokens) * config_.d_ff);
        d_ffn_act_.resize(static_cast<size_t>(batch_tokens) * config_.d_ff);
        d_ffn_out_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
    }

    void ensure_persistent_ffn_backward_scratch() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        d_grad_ffn_out_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_grad_ffn_act_.resize(static_cast<size_t>(batch_tokens) * config_.d_ff);
        d_grad_ffn_pre_.resize(static_cast<size_t>(batch_tokens) * config_.d_ff);
        d_grad_ln1_output_.resize(static_cast<size_t>(batch_tokens) * config_.d_model);
        d_grad_ffn_w1_.resize(ffn_w1_.size());
        d_grad_ffn_b1_.resize(ffn_b1_.size());
        d_grad_ffn_w2_.resize(ffn_w2_.size());
        d_grad_ffn_b2_.resize(ffn_b2_.size());
    }

    void upload_ffn_weights_if_needed() {
        if (!ffn_device_weights_dirty_) {
            return;
        }
        cpt::linalg::copy_host_to_device(d_ffn_w1_.data(), ffn_w1_.data(), ffn_w1_.size() * sizeof(float));
        cpt::linalg::copy_host_to_device(d_ffn_w2_.data(), ffn_w2_.data(), ffn_w2_.size() * sizeof(float));
        if (config_.architecture.use_bias) {
            cpt::linalg::copy_host_to_device(d_ffn_b1_.data(), ffn_b1_.data(), ffn_b1_.size() * sizeof(float));
            cpt::linalg::copy_host_to_device(d_ffn_b2_.data(), ffn_b2_.data(), ffn_b2_.size() * sizeof(float));
        }
        ffn_device_weights_dirty_ = false;
    }

    void forward_ffn_cpu(int batch_tokens) {
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        for (int token = 0; token < batch_tokens; ++token) {
            const int input_base = token * d_model;
            const int ffn_base = token * d_ff;
            for (int out_dim = 0; out_dim < d_ff; ++out_dim) {
                float sum = config_.architecture.use_bias ? ffn_b1_[out_dim] : 0.0f;
                for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                    sum += ln1_output_[input_base + in_dim] * ffn_w1_[static_cast<size_t>(in_dim) * d_ff + out_dim];
                }
                ffn_pre_[ffn_base + out_dim] = sum;
                ffn_act_[ffn_base + out_dim] = gelu(sum);
            }
        }

        for (int token = 0; token < batch_tokens; ++token) {
            const int output_base = token * d_model;
            const int hidden_base = token * d_ff;
            for (int out_dim = 0; out_dim < d_model; ++out_dim) {
                float sum = config_.architecture.use_bias ? ffn_b2_[out_dim] : 0.0f;
                for (int in_dim = 0; in_dim < d_ff; ++in_dim) {
                    sum += ffn_act_[hidden_base + in_dim] * ffn_w2_[static_cast<size_t>(in_dim) * d_model + out_dim];
                }
                ffn_out_[output_base + out_dim] = sum;
            }
        }
    }

    void forward_ffn_cuda(int batch_tokens) {
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        ensure_ffn_device_buffers();
        upload_ffn_weights_if_needed();

        if (!use_cuda_layernorm()) {
            cpt::linalg::copy_host_to_device(d_ln1_output_.data(), ln1_output_.data(), ln1_output_.size() * sizeof(float));
        }
        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_device_on_stream(
                *stream, d_ln1_output_.data(), d_ffn_w1_.data(), d_ffn_pre_.data(), batch_tokens, d_ff, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_device(d_ln1_output_.data(), d_ffn_w1_.data(), d_ffn_pre_.data(), batch_tokens, d_ff, d_model);
        }
        if (config_.architecture.use_bias) {
            cpt::linalg::add_bias_inplace_device(d_ffn_pre_.data(), d_ffn_b1_.data(), batch_tokens, d_ff);
        }
        cpt::linalg::gelu_forward_device(d_ffn_pre_.data(), d_ffn_act_.data(), static_cast<int>(ffn_pre_.size()));
        if (stream != nullptr) {
            cpt::linalg::matmul_device_on_stream(
                *stream, d_ffn_act_.data(), d_ffn_w2_.data(), d_ffn_out_.data(), batch_tokens, d_model, d_ff);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_device(d_ffn_act_.data(), d_ffn_w2_.data(), d_ffn_out_.data(), batch_tokens, d_model, d_ff);
        }
        if (config_.architecture.use_bias) {
            cpt::linalg::add_bias_inplace_device(d_ffn_out_.data(), d_ffn_b2_.data(), batch_tokens, d_model);
        }

        cpt::linalg::copy_device_to_host(ffn_pre_.data(), d_ffn_pre_.data(), ffn_pre_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(ffn_act_.data(), d_ffn_act_.data(), ffn_act_.size() * sizeof(float));
        if (!can_compute_final_residual_on_device()) {
            cpt::linalg::copy_device_to_host(ffn_out_.data(), d_ffn_out_.data(), ffn_out_.size() * sizeof(float));
        }
    }

    void backward_ffn_cpu(
        const std::vector<float>& grad_ffn_out,
        std::vector<float>& grad_ln1_output,
        std::vector<float>& grad_w1,
        std::vector<float>& grad_b1,
        std::vector<float>& grad_w2,
        std::vector<float>& grad_b2,
        int batch_tokens) const {
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        std::vector<float> grad_ffn_act(static_cast<size_t>(batch_tokens) * d_ff, 0.0f);
        std::vector<float> grad_ffn_pre(static_cast<size_t>(batch_tokens) * d_ff, 0.0f);

        for (int token = 0; token < batch_tokens; ++token) {
            const int output_base = token * d_model;
            const int hidden_base = token * d_ff;
            for (int in_dim = 0; in_dim < d_ff; ++in_dim) {
                float sum = 0.0f;
                for (int out_dim = 0; out_dim < d_model; ++out_dim) {
                    grad_w2[static_cast<size_t>(in_dim) * d_model + out_dim] +=
                        ffn_act_[hidden_base + in_dim] * grad_ffn_out[output_base + out_dim];
                    sum += grad_ffn_out[output_base + out_dim] * ffn_w2_[static_cast<size_t>(in_dim) * d_model + out_dim];
                }
                grad_ffn_act[hidden_base + in_dim] = sum;
            }
            if (config_.architecture.use_bias) {
                for (int out_dim = 0; out_dim < d_model; ++out_dim) {
                    grad_b2[out_dim] += grad_ffn_out[output_base + out_dim];
                }
            }
        }

        for (size_t i = 0; i < grad_ffn_pre.size(); ++i) {
            grad_ffn_pre[i] = grad_ffn_act[i] * gelu_derivative(ffn_pre_[i]);
        }

        for (int token = 0; token < batch_tokens; ++token) {
            const int input_base = token * d_model;
            const int hidden_base = token * d_ff;
            for (int in_dim = 0; in_dim < d_model; ++in_dim) {
                float sum = 0.0f;
                for (int out_dim = 0; out_dim < d_ff; ++out_dim) {
                    grad_w1[static_cast<size_t>(in_dim) * d_ff + out_dim] +=
                        ln1_output_[input_base + in_dim] * grad_ffn_pre[hidden_base + out_dim];
                    sum += grad_ffn_pre[hidden_base + out_dim] * ffn_w1_[static_cast<size_t>(in_dim) * d_ff + out_dim];
                }
                grad_ln1_output[input_base + in_dim] = sum;
            }
            if (config_.architecture.use_bias) {
                for (int out_dim = 0; out_dim < d_ff; ++out_dim) {
                    grad_b1[out_dim] += grad_ffn_pre[hidden_base + out_dim];
                }
            }
        }
    }

    void backward_ffn_cuda(
        const std::vector<float>& grad_ffn_out,
        std::vector<float>& grad_ln1_output,
        std::vector<float>& grad_w1,
        std::vector<float>& grad_b1,
        std::vector<float>& grad_w2,
        std::vector<float>& grad_b2) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const int d_ff = config_.d_ff;
        ensure_ffn_device_buffers();
        upload_ffn_weights_if_needed();

        float* grad_ffn_out_device = nullptr;
        float* grad_ffn_act_device = nullptr;
        float* grad_ffn_pre_device = nullptr;
        float* grad_ffn_w1_device = nullptr;
        float* grad_ffn_w2_device = nullptr;
        float* grad_ffn_b1_device = nullptr;
        float* grad_ffn_b2_device = nullptr;
        cpt::linalg::WorkspaceArena* arena = active_workspace();
        if (arena != nullptr) {
            constexpr size_t kWorkspaceAlignment = 256;
            const size_t activation_size = static_cast<size_t>(batch_tokens) * d_model;
            const size_t ffn_activation_size = static_cast<size_t>(batch_tokens) * d_ff;
            std::vector<size_t> scratch_sizes = {
                activation_size,
                ffn_activation_size,
                ffn_activation_size,
                ffn_w1_.size(),
                ffn_w2_.size(),
            };
            if (config_.architecture.use_bias) {
                scratch_sizes.push_back(ffn_b1_.size());
                scratch_sizes.push_back(ffn_b2_.size());
            }
            size_t scratch_bytes = 0;
            const std::vector<size_t> offsets =
                build_float_workspace_offsets(scratch_sizes, kWorkspaceAlignment, scratch_bytes);
            cpt::linalg::Workspace scratch = arena->allocate(scratch_bytes, kWorkspaceAlignment);
            grad_ffn_out_device = workspace_float_at(scratch, offsets[0]);
            grad_ffn_act_device = workspace_float_at(scratch, offsets[1]);
            grad_ffn_pre_device = workspace_float_at(scratch, offsets[2]);
            grad_ffn_w1_device = workspace_float_at(scratch, offsets[3]);
            grad_ffn_w2_device = workspace_float_at(scratch, offsets[4]);
            if (config_.architecture.use_bias) {
                grad_ffn_b1_device = workspace_float_at(scratch, offsets[5]);
                grad_ffn_b2_device = workspace_float_at(scratch, offsets[6]);
            }
            d_grad_ln1_output_.resize(activation_size);
        } else {
            ensure_persistent_ffn_backward_scratch();
            grad_ffn_out_device = d_grad_ffn_out_.data();
            grad_ffn_act_device = d_grad_ffn_act_.data();
            grad_ffn_pre_device = d_grad_ffn_pre_.data();
            grad_ffn_w1_device = d_grad_ffn_w1_.data();
            grad_ffn_w2_device = d_grad_ffn_w2_.data();
            grad_ffn_b1_device = d_grad_ffn_b1_.data();
            grad_ffn_b2_device = d_grad_ffn_b2_.data();
        }

        cpt::linalg::copy_host_to_device(grad_ffn_out_device, grad_ffn_out.data(), grad_ffn_out.size() * sizeof(float));
        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_ffn_act_.data(), grad_ffn_out_device, grad_ffn_w2_device, d_ff, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_ffn_out_device, d_ffn_w2_.data(), grad_ffn_act_device, batch_tokens, d_ff, d_model);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_lhs_device(
                d_ffn_act_.data(), grad_ffn_out_device, grad_ffn_w2_device, d_ff, d_model, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device(
                grad_ffn_out_device, d_ffn_w2_.data(), grad_ffn_act_device, batch_tokens, d_ff, d_model);
        }
        cpt::linalg::gelu_backward_device(
            d_ffn_pre_.data(), grad_ffn_act_device, grad_ffn_pre_device, static_cast<int>(ffn_pre_.size()));
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_ln1_output_.data(), grad_ffn_pre_device, grad_ffn_w1_device, d_model, d_ff, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, grad_ffn_pre_device, d_ffn_w1_.data(), d_grad_ln1_output_.data(), batch_tokens, d_model, d_ff);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_lhs_device(
                d_ln1_output_.data(), grad_ffn_pre_device, grad_ffn_w1_device, d_model, d_ff, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device(
                grad_ffn_pre_device, d_ffn_w1_.data(), d_grad_ln1_output_.data(), batch_tokens, d_model, d_ff);
        }

        if (config_.architecture.use_bias) {
            cpt::linalg::reduce_columns_device(grad_ffn_pre_device, grad_ffn_b1_device, batch_tokens, d_ff);
            cpt::linalg::reduce_columns_device(grad_ffn_out_device, grad_ffn_b2_device, batch_tokens, d_model);
        }

        cpt::linalg::copy_device_to_host(grad_w1.data(), grad_ffn_w1_device, grad_w1.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_w2.data(), grad_ffn_w2_device, grad_w2.size() * sizeof(float));
        if (!use_cuda_layernorm()) {
            cpt::linalg::copy_device_to_host(grad_ln1_output.data(), d_grad_ln1_output_.data(), grad_ln1_output.size() * sizeof(float));
        }
        if (config_.architecture.use_bias) {
            cpt::linalg::copy_device_to_host(grad_b1.data(), grad_ffn_b1_device, grad_b1.size() * sizeof(float));
            cpt::linalg::copy_device_to_host(grad_b2.data(), grad_ffn_b2_device, grad_b2.size() * sizeof(float));
        }
    }

    const TransformerConfig& config_;
    cpt::linalg::LinalgRuntime* linalg_runtime_ = nullptr;

    std::vector<float> wq_;
    std::vector<float> wk_;
    std::vector<float> wv_;
    std::vector<float> wo_;
    std::vector<float> ffn_w1_;
    std::vector<float> ffn_b1_;
    std::vector<float> ffn_w2_;
    std::vector<float> ffn_b2_;
    std::vector<float> ln1_scale_;
    std::vector<float> ln1_bias_;
    std::vector<float> ln2_scale_;
    std::vector<float> ln2_bias_;
    std::vector<float> grad_wq_;
    std::vector<float> grad_wk_;
    std::vector<float> grad_wv_;
    std::vector<float> grad_wo_;
    std::vector<float> grad_ffn_w1_;
    std::vector<float> grad_ffn_b1_;
    std::vector<float> grad_ffn_w2_;
    std::vector<float> grad_ffn_b2_;
    std::vector<float> grad_ln1_scale_;
    std::vector<float> grad_ln1_bias_;
    std::vector<float> grad_ln2_scale_;
    std::vector<float> grad_ln2_bias_;
    std::vector<float> wq_m_;
    std::vector<float> wq_v_;
    std::vector<float> wk_m_;
    std::vector<float> wk_v_;
    std::vector<float> wv_m_;
    std::vector<float> wv_v_;
    std::vector<float> wo_m_;
    std::vector<float> wo_v_;
    std::vector<float> ffn_w1_m_;
    std::vector<float> ffn_w1_v_;
    std::vector<float> ffn_b1_m_;
    std::vector<float> ffn_b1_v_;
    std::vector<float> ffn_w2_m_;
    std::vector<float> ffn_w2_v_;
    std::vector<float> ffn_b2_m_;
    std::vector<float> ffn_b2_v_;
    std::vector<float> ln1_scale_m_;
    std::vector<float> ln1_scale_v_;
    std::vector<float> ln1_bias_m_;
    std::vector<float> ln1_bias_v_;
    std::vector<float> ln2_scale_m_;
    std::vector<float> ln2_scale_v_;
    std::vector<float> ln2_bias_m_;
    std::vector<float> ln2_bias_v_;
    cpt::linalg::DeviceBuffer d_input_cache_;
    cpt::linalg::DeviceBuffer d_wq_row_;
    cpt::linalg::DeviceBuffer d_wk_row_;
    cpt::linalg::DeviceBuffer d_wv_row_;
    cpt::linalg::DeviceBuffer d_q_;
    cpt::linalg::DeviceBuffer d_k_;
    cpt::linalg::DeviceBuffer d_v_;
    cpt::linalg::DeviceBuffer d_grad_q_;
    cpt::linalg::DeviceBuffer d_grad_k_;
    cpt::linalg::DeviceBuffer d_grad_v_;
    cpt::linalg::DeviceBuffer d_grad_wq_row_;
    cpt::linalg::DeviceBuffer d_grad_wk_row_;
    cpt::linalg::DeviceBuffer d_grad_wv_row_;
    cpt::linalg::DeviceBuffer d_grad_input_qkv_;
    cpt::linalg::DeviceBuffer d_grad_input_scratch_;
    cpt::linalg::DeviceBuffer d_attn_probs_core_;
    cpt::linalg::DeviceBuffer d_attn_concat_core_;
    cpt::linalg::DeviceBuffer d_grad_attn_concat_core_;
    cpt::linalg::DeviceBuffer d_grad_q_core_;
    cpt::linalg::DeviceBuffer d_grad_k_core_;
    cpt::linalg::DeviceBuffer d_grad_v_core_;
    cpt::linalg::DeviceBuffer d_attn_concat_;
    cpt::linalg::DeviceBuffer d_wo_;
    cpt::linalg::DeviceBuffer d_attn_linear_out_;
    cpt::linalg::DeviceBuffer d_grad_attn_residual_;
    cpt::linalg::DeviceBuffer d_grad_attn_concat_;
    cpt::linalg::DeviceBuffer d_grad_wo_;
    cpt::linalg::DeviceBuffer d_ln1_input_norm_;
    cpt::linalg::DeviceBuffer d_ln1_scale_;
    cpt::linalg::DeviceBuffer d_ln1_bias_;
    cpt::linalg::DeviceBuffer d_ln1_xhat_;
    cpt::linalg::DeviceBuffer d_ln1_inv_std_;
    cpt::linalg::DeviceBuffer d_grad_ln1_input_norm_;
    cpt::linalg::DeviceBuffer d_grad_ln1_scale_;
    cpt::linalg::DeviceBuffer d_grad_ln1_bias_;
    cpt::linalg::DeviceBuffer d_ln2_input_norm_;
    cpt::linalg::DeviceBuffer d_ln2_output_;
    cpt::linalg::DeviceBuffer d_ln2_scale_;
    cpt::linalg::DeviceBuffer d_ln2_bias_;
    cpt::linalg::DeviceBuffer d_ln2_xhat_;
    cpt::linalg::DeviceBuffer d_ln2_inv_std_;
    cpt::linalg::DeviceBuffer d_grad_ln2_output_norm_;
    cpt::linalg::DeviceBuffer d_grad_ln2_input_norm_;
    cpt::linalg::DeviceBuffer d_grad_ln2_scale_;
    cpt::linalg::DeviceBuffer d_grad_ln2_bias_;
    cpt::linalg::DeviceBuffer d_ln1_output_;
    cpt::linalg::DeviceBuffer d_ffn_w1_;
    cpt::linalg::DeviceBuffer d_ffn_b1_;
    cpt::linalg::DeviceBuffer d_ffn_w2_;
    cpt::linalg::DeviceBuffer d_ffn_b2_;
    cpt::linalg::DeviceBuffer d_ffn_pre_;
    cpt::linalg::DeviceBuffer d_ffn_act_;
    cpt::linalg::DeviceBuffer d_ffn_out_;
    cpt::linalg::DeviceBuffer d_grad_ffn_out_;
    cpt::linalg::DeviceBuffer d_grad_ffn_act_;
    cpt::linalg::DeviceBuffer d_grad_ffn_pre_;
    cpt::linalg::DeviceBuffer d_grad_ln1_output_;
    cpt::linalg::DeviceBuffer d_grad_ffn_w1_;
    cpt::linalg::DeviceBuffer d_grad_ffn_b1_;
    cpt::linalg::DeviceBuffer d_grad_ffn_w2_;
    cpt::linalg::DeviceBuffer d_grad_ffn_b2_;
    AdamWDeviceUpdater optimizer_;
    bool qkv_device_weights_dirty_ = true;
    bool attention_output_device_weights_dirty_ = true;
    bool ffn_device_weights_dirty_ = true;
    bool layernorm_device_weights_dirty_ = true;

    std::vector<float> input_cache_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_probs_;
    std::vector<float> attn_concat_;
    std::vector<float> attn_linear_out_;
    std::vector<float> attn_residual_;
    std::vector<float> ln1_output_;
    std::vector<float> ln1_xhat_;
    std::vector<float> ln1_inv_std_;
    std::vector<float> ffn_pre_;
    std::vector<float> ffn_act_;
    std::vector<float> ffn_out_;
    std::vector<float> final_residual_;
    std::vector<float> output_cache_;
    std::vector<float> ln2_xhat_;
    std::vector<float> ln2_inv_std_;
    std::vector<float> qkv_weight_row_scratch_;
    std::vector<float> qkv_grad_row_scratch_;
    std::vector<float> qkv_grad_input_scratch_;
};

class LinearOutputHeadRuntime final : public IOutputHeadRuntime {
public:
    explicit LinearOutputHeadRuntime(const TransformerConfig& config, cpt::linalg::LinalgRuntime* linalg_runtime)
        : config_(config),
          linalg_runtime_(linalg_runtime),
          final_linear_(static_cast<size_t>(config.d_model) * config.vocab_size, 0.0f),
          grad_weight_(final_linear_.size(), 0.0f),
          final_linear_m_(final_linear_.size(), 0.0f),
          final_linear_v_(final_linear_.size(), 0.0f),
          grad_weight_scratch_(final_linear_.size(), 0.0f) {
    }

    void init_parameters() override {
        initialize_vector_random(final_linear_);
        device_weight_dirty_ = true;
    }

    void project(const std::vector<float>& hidden, std::vector<float>& logits) override {
        hidden_cache_ = hidden;
        if (use_cuda()) {
            project_cuda(logits);
            return;
        }
        project_cpu(logits);
    }

    bool supports_device_cross_entropy() const override {
        return use_cuda();
    }

    void project_for_device_cross_entropy(const std::vector<float>& hidden) override {
        if (!use_cuda()) {
            throw std::runtime_error("Device cross entropy requires the CUDA output head backend.");
        }
        hidden_cache_ = hidden;
        project_cuda_device();
    }

    float device_cross_entropy_loss(const std::vector<int>& target_ids) override {
        if (!use_cuda()) {
            throw std::runtime_error("Device cross entropy requires the CUDA output head backend.");
        }
        return compute_device_cross_entropy_gradient(target_ids);
    }

    float device_cross_entropy_loss_and_backward(
        const std::vector<int>& target_ids,
        std::vector<float>& grad_hidden) override {
        if (!use_cuda()) {
            throw std::runtime_error("Device cross entropy requires the CUDA output head backend.");
        }
        const float loss = compute_device_cross_entropy_gradient(target_ids);
        backward_cuda_from_device_gradient(grad_hidden);
        return loss;
    }

    void zero_gradients() override {
        zero_vector(grad_weight_);
    }

    void backward(const std::vector<float>& grad_output, std::vector<float>& grad_hidden) override {
        if (use_cuda()) {
            backward_cuda(grad_output, grad_hidden);
            return;
        }
        backward_cpu(grad_output, grad_hidden);
    }

    void append_gradient_views(std::vector<std::vector<float>*>& grads) override {
        grads.push_back(&grad_weight_);
    }

    void apply_gradients(float learning_rate, int64_t step) override {
        adamw_update_parameter(
            config_, optimizer_, final_linear_, final_linear_m_, final_linear_v_, grad_weight_, learning_rate, step, true, "output_head.weight");
        device_weight_dirty_ = true;
    }

    void save(std::ostream& out) const {
        write_vector(out, final_linear_);
        write_vector(out, final_linear_m_);
        write_vector(out, final_linear_v_);
    }

    void load(std::istream& in) {
        read_vector(in, final_linear_);
        read_vector(in, final_linear_m_);
        read_vector(in, final_linear_v_);
        grad_weight_scratch_.assign(final_linear_.size(), 0.0f);
        device_weight_dirty_ = true;
    }

private:
    bool use_cuda() const {
        return config_.cuda_output_head;
    }

    void ensure_device_buffers() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t hidden_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        const size_t logits_size = static_cast<size_t>(batch_tokens) * config_.vocab_size;

        d_hidden_.resize(hidden_size);
        d_weight_.resize(final_linear_.size());
        d_logits_.resize(logits_size);
        d_grad_output_.resize(logits_size);
        d_target_ids_.resize(static_cast<size_t>(batch_tokens));
        d_losses_.resize(static_cast<size_t>(batch_tokens));
    }

    cpt::linalg::WorkspaceArena* active_workspace() const {
        return active_workspace_for(config_, linalg_runtime_);
    }

    const cpt::linalg::Stream* active_stream() const {
        return active_stream_for(config_, linalg_runtime_);
    }

    void ensure_persistent_backward_scratch(size_t hidden_size) {
        d_grad_weight_.resize(final_linear_.size());
        d_grad_hidden_.resize(hidden_size);
    }

    void upload_output_weights_if_needed() {
        if (!device_weight_dirty_) {
            return;
        }
        cpt::linalg::copy_host_to_device(d_weight_.data(), final_linear_.data(), final_linear_.size() * sizeof(float));
        device_weight_dirty_ = false;
    }

    void project_cpu(std::vector<float>& logits) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const int vocab_size = config_.vocab_size;
        logits.assign(static_cast<size_t>(batch_tokens) * vocab_size, 0.0f);

        for (int token = 0; token < batch_tokens; ++token) {
            const int hidden_base = token * d_model;
            const int logits_base = token * vocab_size;
            for (int vocab = 0; vocab < vocab_size; ++vocab) {
                float sum = 0.0f;
                for (int dim = 0; dim < d_model; ++dim) {
                    sum += hidden_cache_[hidden_base + dim] * final_linear_[static_cast<size_t>(dim) * vocab_size + vocab];
                }
                logits[logits_base + vocab] = sum;
            }
        }
    }

    void project_cuda_device() {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const size_t hidden_size = static_cast<size_t>(batch_tokens) * d_model;

        ensure_device_buffers();
        cpt::linalg::copy_host_to_device(d_hidden_.data(), hidden_cache_.data(), hidden_size * sizeof(float));
        upload_output_weights_if_needed();

        cpt::linalg::matmul_device(
            d_hidden_.data(), d_weight_.data(), d_logits_.data(), batch_tokens, config_.vocab_size, d_model);
    }

    void project_cuda(std::vector<float>& logits) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t logits_size = static_cast<size_t>(batch_tokens) * config_.vocab_size;

        project_cuda_device();
        logits.resize(logits_size);
        cpt::linalg::copy_device_to_host(logits.data(), d_logits_.data(), logits_size * sizeof(float));
    }

    void backward_cpu(const std::vector<float>& grad_output, std::vector<float>& grad_hidden) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const int vocab_size = config_.vocab_size;

        grad_weight_scratch_.assign(final_linear_.size(), 0.0f);
        grad_hidden.assign(static_cast<size_t>(batch_tokens) * d_model, 0.0f);

        for (int token = 0; token < batch_tokens; ++token) {
            const int hidden_base = token * d_model;
            const int logits_base = token * vocab_size;
            for (int dim = 0; dim < d_model; ++dim) {
                float sum = 0.0f;
                for (int vocab = 0; vocab < vocab_size; ++vocab) {
                    const float grad = grad_output[logits_base + vocab];
                    grad_weight_scratch_[static_cast<size_t>(dim) * vocab_size + vocab] += hidden_cache_[hidden_base + dim] * grad;
                    sum += grad * final_linear_[static_cast<size_t>(dim) * vocab_size + vocab];
                }
                grad_hidden[hidden_base + dim] = sum;
            }
        }

        add_in_place(grad_weight_, grad_weight_scratch_);
    }

    float compute_device_cross_entropy_gradient(const std::vector<int>& target_ids) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int vocab_size = config_.vocab_size;
        if (target_ids.size() < static_cast<size_t>(batch_tokens)) {
            throw std::runtime_error("Not enough target ids for device cross entropy.");
        }

        ensure_device_buffers();
        cpt::linalg::copy_host_to_device(d_target_ids_.data(), target_ids.data(), static_cast<size_t>(batch_tokens) * sizeof(int));
        cpt::linalg::cross_entropy_loss_gradient_device(
            d_logits_.data(),
            d_target_ids_.data(),
            d_grad_output_.data(),
            d_losses_.data(),
            batch_tokens,
            vocab_size,
            1.0f / static_cast<float>(batch_tokens));

        loss_scratch_.resize(static_cast<size_t>(batch_tokens));
        cpt::linalg::copy_device_to_host(loss_scratch_.data(), d_losses_.data(), loss_scratch_.size() * sizeof(float));

        float loss = 0.0f;
        for (float token_loss : loss_scratch_) {
            require_finite_value(token_loss, "device loss");
            loss += token_loss;
        }
        loss /= static_cast<float>(batch_tokens);
        require_finite_value(loss, "device loss");
        return loss;
    }

    void backward_cuda_from_device_gradient(std::vector<float>& grad_hidden) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int d_model = config_.d_model;
        const int vocab_size = config_.vocab_size;
        const size_t hidden_size = static_cast<size_t>(batch_tokens) * d_model;

        ensure_device_buffers();
        upload_output_weights_if_needed();

        float* grad_weight_device = nullptr;
        float* grad_hidden_device = nullptr;
        cpt::linalg::WorkspaceArena* arena = active_workspace();
        if (arena != nullptr) {
            constexpr size_t kWorkspaceAlignment = 256;
            const size_t grad_weight_bytes = final_linear_.size() * sizeof(float);
            const size_t grad_hidden_offset = align_workspace_offset(grad_weight_bytes, kWorkspaceAlignment);
            const size_t grad_hidden_bytes = hidden_size * sizeof(float);
            if (grad_hidden_offset > std::numeric_limits<size_t>::max() - grad_hidden_bytes) {
                throw std::runtime_error("Output head workspace request overflow.");
            }
            cpt::linalg::Workspace scratch = arena->allocate(grad_hidden_offset + grad_hidden_bytes, kWorkspaceAlignment);
            char* scratch_bytes = static_cast<char*>(scratch.data);
            grad_weight_device = reinterpret_cast<float*>(scratch_bytes);
            grad_hidden_device = reinterpret_cast<float*>(scratch_bytes + grad_hidden_offset);
        } else {
            ensure_persistent_backward_scratch(hidden_size);
            grad_weight_device = d_grad_weight_.data();
            grad_hidden_device = d_grad_hidden_.data();
        }

        const cpt::linalg::Stream* stream = active_stream();
        if (stream != nullptr) {
            cpt::linalg::matmul_transpose_lhs_device_on_stream(
                *stream, d_hidden_.data(), d_grad_output_.data(), grad_weight_device, d_model, vocab_size, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device_on_stream(
                *stream, d_grad_output_.data(), d_weight_.data(), grad_hidden_device, batch_tokens, d_model, vocab_size);
            cpt::linalg::synchronize_stream(*stream);
        } else {
            cpt::linalg::matmul_transpose_lhs_device(
                d_hidden_.data(), d_grad_output_.data(), grad_weight_device, d_model, vocab_size, batch_tokens);
            cpt::linalg::matmul_transpose_rhs_device(
                d_grad_output_.data(), d_weight_.data(), grad_hidden_device, batch_tokens, d_model, vocab_size);
        }

        grad_weight_scratch_.resize(final_linear_.size());
        grad_hidden.resize(hidden_size);
        cpt::linalg::copy_device_to_host(grad_weight_scratch_.data(), grad_weight_device, final_linear_.size() * sizeof(float));
        cpt::linalg::copy_device_to_host(grad_hidden.data(), grad_hidden_device, hidden_size * sizeof(float));

        add_in_place(grad_weight_, grad_weight_scratch_);
    }

    void backward_cuda(const std::vector<float>& grad_output, std::vector<float>& grad_hidden) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const size_t hidden_size = static_cast<size_t>(batch_tokens) * config_.d_model;
        const size_t logits_size = static_cast<size_t>(batch_tokens) * config_.vocab_size;

        ensure_device_buffers();
        cpt::linalg::copy_host_to_device(d_hidden_.data(), hidden_cache_.data(), hidden_size * sizeof(float));
        cpt::linalg::copy_host_to_device(d_grad_output_.data(), grad_output.data(), logits_size * sizeof(float));
        backward_cuda_from_device_gradient(grad_hidden);
    }

    const TransformerConfig& config_;
    cpt::linalg::LinalgRuntime* linalg_runtime_ = nullptr;
    std::vector<float> final_linear_;
    std::vector<float> grad_weight_;
    std::vector<float> final_linear_m_;
    std::vector<float> final_linear_v_;
    std::vector<float> hidden_cache_;
    std::vector<float> grad_weight_scratch_;
    cpt::linalg::DeviceBuffer d_hidden_;
    cpt::linalg::DeviceBuffer d_weight_;
    cpt::linalg::DeviceBuffer d_logits_;
    cpt::linalg::DeviceBuffer d_grad_output_;
    cpt::linalg::DeviceBuffer d_grad_weight_;
    cpt::linalg::DeviceBuffer d_grad_hidden_;
    cpt::linalg::IntDeviceBuffer d_target_ids_;
    cpt::linalg::DeviceBuffer d_losses_;
    std::vector<float> loss_scratch_;
    AdamWDeviceUpdater optimizer_;
    bool device_weight_dirty_ = true;
};

class DecoderOnlyModelRuntime final : public IModelRuntime {
public:
    explicit DecoderOnlyModelRuntime(const TransformerConfig& config, cpt::linalg::LinalgRuntime* linalg_runtime)
        : config_(config),
          linalg_runtime_(linalg_runtime),
          embedding_(std::make_unique<LearnedEmbeddingRuntime>(config_)),
          output_head_(std::make_unique<LinearOutputHeadRuntime>(config_, linalg_runtime_)) {
        for (int layer = 0; layer < config_.n_layers; ++layer) {
            blocks_.push_back(std::make_unique<DecoderBlockRuntime>(config_, linalg_runtime_));
        }
    }

    void init_parameters() override {
        embedding_->init_parameters();
        for (auto& block : blocks_) {
            block->init_parameters();
        }
        output_head_->init_parameters();
        zero_component_gradients();
        optimizer_step_ = 0;
        accumulation_step_ = 0;
        just_applied_update_ = false;
    }

    void load_checkpoint(const std::string& path) override {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Failed to open checkpoint for reading: " + path);
        }

        std::uint32_t magic = 0;
        std::uint32_t version = 0;
        read_binary(in, magic);
        read_binary(in, version);
        if (magic != kCheckpointMagic || version != kCheckpointVersion) {
            throw std::runtime_error("Unsupported checkpoint format: " + path);
        }

        int32_t vocab_size = 0;
        int32_t d_model = 0;
        int32_t d_ff = 0;
        int32_t n_heads = 0;
        int32_t seq_len = 0;
        int32_t n_layers = 0;
        int32_t batch_size = 0;
        float learning_rate = 0.0f;
        float adam_beta1 = 0.0f;
        float adam_beta2 = 0.0f;
        float adam_epsilon = 0.0f;
        float weight_decay = 0.0f;
        float max_grad_norm = 0.0f;
        int32_t gradient_accumulation_steps = 0;
        int32_t lr_schedule = 0;
        int32_t warmup_steps = 0;
        int32_t lr_decay_steps = 0;
        float min_learning_rate = 0.0f;
        read_binary(in, vocab_size);
        read_binary(in, d_model);
        read_binary(in, d_ff);
        read_binary(in, n_heads);
        read_binary(in, seq_len);
        read_binary(in, n_layers);
        read_binary(in, batch_size);
        read_binary(in, learning_rate);
        read_binary(in, adam_beta1);
        read_binary(in, adam_beta2);
        read_binary(in, adam_epsilon);
        read_binary(in, weight_decay);
        read_binary(in, max_grad_norm);
        read_binary(in, gradient_accumulation_steps);
        read_binary(in, lr_schedule);
        read_binary(in, warmup_steps);
        read_binary(in, lr_decay_steps);
        read_binary(in, min_learning_rate);
        read_binary(in, optimizer_step_);

        if (vocab_size != config_.vocab_size || d_model != config_.d_model || d_ff != config_.d_ff ||
            n_heads != config_.n_heads || seq_len != config_.seq_len || n_layers != config_.n_layers ||
            batch_size != config_.batch_size) {
            throw std::runtime_error("Checkpoint config does not match the current trainer configuration: " + path);
        }
        if (!nearly_equal(learning_rate, config_.learning_rate) ||
            !nearly_equal(adam_beta1, config_.adam_beta1) ||
            !nearly_equal(adam_beta2, config_.adam_beta2) ||
            !nearly_equal(adam_epsilon, config_.adam_epsilon) ||
            !nearly_equal(weight_decay, config_.weight_decay) ||
            !nearly_equal(max_grad_norm, config_.max_grad_norm) ||
            gradient_accumulation_steps != config_.gradient_accumulation_steps ||
            lr_schedule != static_cast<int32_t>(config_.lr_schedule) ||
            warmup_steps != config_.warmup_steps ||
            lr_decay_steps != config_.lr_decay_steps ||
            !nearly_equal(min_learning_rate, config_.min_learning_rate)) {
            throw std::runtime_error("Checkpoint optimizer or schedule settings do not match the current trainer configuration: " + path);
        }

        static_cast<LearnedEmbeddingRuntime*>(embedding_.get())->load(in);
        for (auto& block : blocks_) {
            static_cast<DecoderBlockRuntime*>(block.get())->load(in);
        }
        static_cast<LinearOutputHeadRuntime*>(output_head_.get())->load(in);
        zero_component_gradients();
        accumulation_step_ = 0;
        just_applied_update_ = false;
        require_stream_ok(in, path);
    }

    void save_checkpoint(const std::string& path) const override {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open checkpoint for writing: " + path);
        }

        write_binary(out, kCheckpointMagic);
        write_binary(out, kCheckpointVersion);
        write_binary(out, static_cast<int32_t>(config_.vocab_size));
        write_binary(out, static_cast<int32_t>(config_.d_model));
        write_binary(out, static_cast<int32_t>(config_.d_ff));
        write_binary(out, static_cast<int32_t>(config_.n_heads));
        write_binary(out, static_cast<int32_t>(config_.seq_len));
        write_binary(out, static_cast<int32_t>(config_.n_layers));
        write_binary(out, static_cast<int32_t>(config_.batch_size));
        write_binary(out, config_.learning_rate);
        write_binary(out, config_.adam_beta1);
        write_binary(out, config_.adam_beta2);
        write_binary(out, config_.adam_epsilon);
        write_binary(out, config_.weight_decay);
        write_binary(out, config_.max_grad_norm);
        write_binary(out, static_cast<int32_t>(config_.gradient_accumulation_steps));
        write_binary(out, static_cast<int32_t>(config_.lr_schedule));
        write_binary(out, static_cast<int32_t>(config_.warmup_steps));
        write_binary(out, static_cast<int32_t>(config_.lr_decay_steps));
        write_binary(out, config_.min_learning_rate);
        write_binary(out, optimizer_step_);

        static_cast<const LearnedEmbeddingRuntime*>(embedding_.get())->save(out);
        for (const auto& block : blocks_) {
            static_cast<const DecoderBlockRuntime*>(block.get())->save(out);
        }
        static_cast<const LinearOutputHeadRuntime*>(output_head_.get())->save(out);
        require_stream_ok(out, path);
    }

    float eval_loss(const std::vector<int>& input_ids, const std::vector<int>& target_ids) override {
        reset_linalg_workspaces();
        embedding_->encode(input_ids, hidden_a_);

        std::vector<float>* current_hidden = &hidden_a_;
        std::vector<float>* next_hidden = &hidden_b_;
        for (auto& block : blocks_) {
            block->forward(*current_hidden, *next_hidden);
            std::swap(current_hidden, next_hidden);
        }

        if (output_head_->supports_device_cross_entropy()) {
            output_head_->project_for_device_cross_entropy(*current_hidden);
            return output_head_->device_cross_entropy_loss(target_ids);
        }

        output_head_->project(*current_hidden, logits_);
        float loss = 0.0f;
        compute_loss_and_gradient(logits_, target_ids, loss, grad_logits_);
        return loss;
    }

    void next_token_logits(const std::vector<int>& input_ids, int position, std::vector<float>& logits) override {
        reset_linalg_workspaces();
        const int batch_tokens = config_.batch_size * config_.seq_len;
        if (input_ids.size() < static_cast<size_t>(batch_tokens)) {
            throw std::runtime_error("Generation input is smaller than the configured batch shape.");
        }
        if (position < 0 || position >= config_.seq_len) {
            throw std::runtime_error("Generation position is outside the configured sequence length.");
        }

        embedding_->encode(input_ids, hidden_a_);

        std::vector<float>* current_hidden = &hidden_a_;
        std::vector<float>* next_hidden = &hidden_b_;
        for (auto& block : blocks_) {
            block->forward(*current_hidden, *next_hidden);
            std::swap(current_hidden, next_hidden);
        }

        output_head_->project(*current_hidden, logits_);
        const int vocab_size = config_.vocab_size;
        const size_t source_offset = static_cast<size_t>(position) * vocab_size;
        logits.assign(logits_.begin() + source_offset, logits_.begin() + source_offset + vocab_size);
        require_finite_vector(logits, "generation_logits");
    }

    float current_learning_rate() const override {
        return compute_learning_rate(config_, optimizer_step_);
    }

    bool just_applied_update() const override {
        return just_applied_update_;
    }

    int accumulation_step() const override {
        return accumulation_step_;
    }

    int gradient_accumulation_steps() const override {
        return config_.gradient_accumulation_steps;
    }

    int64_t step() const override {
        return optimizer_step_;
    }

    float train_step(const std::vector<int>& input_ids, const std::vector<int>& target_ids) override {
        reset_linalg_workspaces();
        if (accumulation_step_ == 0) {
            zero_component_gradients();
        }

        embedding_->encode(input_ids, hidden_a_);

        std::vector<float>* current_hidden = &hidden_a_;
        std::vector<float>* next_hidden = &hidden_b_;
        for (auto& block : blocks_) {
            block->forward(*current_hidden, *next_hidden);
            std::swap(current_hidden, next_hidden);
        }

        float loss = 0.0f;
        if (output_head_->supports_device_cross_entropy()) {
            output_head_->project_for_device_cross_entropy(*current_hidden);
            loss = output_head_->device_cross_entropy_loss_and_backward(target_ids, grad_a_);
        } else {
            output_head_->project(*current_hidden, logits_);
            compute_loss_and_gradient(logits_, target_ids, loss, grad_logits_);
            output_head_->backward(grad_logits_, grad_a_);
        }
        std::vector<float>* current_grad = &grad_a_;
        std::vector<float>* next_grad = &grad_b_;

        for (int layer = static_cast<int>(blocks_.size()) - 1; layer >= 0; --layer) {
            blocks_[layer]->backward(*current_grad, *next_grad);
            std::swap(current_grad, next_grad);
        }

        embedding_->backward(input_ids, *current_grad);
        ++accumulation_step_;
        just_applied_update_ = false;

        if (accumulation_step_ >= config_.gradient_accumulation_steps) {
            std::vector<std::vector<float>*> grads;
            collect_gradient_views(grads);
            if (config_.gradient_accumulation_steps > 1) {
                scale_gradients(grads, 1.0f / static_cast<float>(config_.gradient_accumulation_steps));
            }
            average_gradients_distributed(config_, optimizer_step_ + 1, grads);
            clip_gradients_by_global_norm(grads, config_.max_grad_norm);

            ++optimizer_step_;
            const float learning_rate = compute_learning_rate(config_, optimizer_step_);
            output_head_->apply_gradients(learning_rate, optimizer_step_);
            for (auto& block : blocks_) {
                block->apply_gradients(learning_rate, optimizer_step_);
            }
            embedding_->apply_gradients(learning_rate, optimizer_step_);

            zero_component_gradients();
            accumulation_step_ = 0;
            just_applied_update_ = true;
        }
        return loss;
    }

private:
    void reset_linalg_workspaces() {
        if (linalg_runtime_ != nullptr) {
            linalg_runtime_->reset_workspaces();
        }
    }

    void zero_component_gradients() {
        embedding_->zero_gradients();
        for (auto& block : blocks_) {
            block->zero_gradients();
        }
        output_head_->zero_gradients();
    }

    void collect_gradient_views(std::vector<std::vector<float>*>& grads) {
        embedding_->append_gradient_views(grads);
        for (auto& block : blocks_) {
            block->append_gradient_views(grads);
        }
        output_head_->append_gradient_views(grads);
    }

    void compute_loss_and_gradient(
        const std::vector<float>& logits,
        const std::vector<int>& target_ids,
        float& loss_out,
        std::vector<float>& grad_output) {
        const int batch_tokens = config_.batch_size * config_.seq_len;
        const int vocab_size = config_.vocab_size;
        loss_out = 0.0f;
        grad_output.assign(static_cast<size_t>(batch_tokens) * vocab_size, 0.0f);

        std::vector<float> probs(vocab_size, 0.0f);
        for (int idx = 0; idx < batch_tokens; ++idx) {
            const int target = target_ids[idx];
            if (target < 0 || target >= vocab_size) {
                continue;
            }

            const int base = idx * vocab_size;
            float max_logit = logits[base];
            require_finite_value(max_logit, "logits");
            for (int vocab = 1; vocab < vocab_size; ++vocab) {
                require_finite_value(logits[base + vocab], "logits");
                max_logit = std::max(max_logit, logits[base + vocab]);
            }

            float sum_exp = 0.0f;
            for (int vocab = 0; vocab < vocab_size; ++vocab) {
                const float ex = std::exp(logits[base + vocab] - max_logit);
                require_finite_value(ex, "softmax exponentials");
                probs[vocab] = ex;
                sum_exp += ex;
            }
            require_finite_value(sum_exp, "softmax denominator");

            loss_out += std::log(sum_exp) + max_logit - logits[base + target];
            for (int vocab = 0; vocab < vocab_size; ++vocab) {
                grad_output[base + vocab] = probs[vocab] / sum_exp;
            }
            grad_output[base + target] -= 1.0f;
        }

        loss_out /= static_cast<float>(batch_tokens);
        require_finite_value(loss_out, "loss");
        const float scale = 1.0f / static_cast<float>(batch_tokens);
        for (float& grad : grad_output) {
            grad *= scale;
        }
        require_finite_vector(grad_output, "loss_gradient");
    }

    const TransformerConfig config_;
    cpt::linalg::LinalgRuntime* linalg_runtime_ = nullptr;
    std::unique_ptr<IEmbeddingRuntime> embedding_;
    std::vector<std::unique_ptr<IBlockRuntime>> blocks_;
    std::unique_ptr<IOutputHeadRuntime> output_head_;
    std::vector<float> hidden_a_;
    std::vector<float> hidden_b_;
    std::vector<float> logits_;
    std::vector<float> grad_logits_;
    std::vector<float> grad_a_;
    std::vector<float> grad_b_;
    int64_t optimizer_step_ = 0;
    int accumulation_step_ = 0;
    bool just_applied_update_ = false;
};

} // namespace

TransformerConfig load_transformer_config_from_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open checkpoint for reading: " + path);
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    read_binary(in, magic);
    read_binary(in, version);
    if (magic != kCheckpointMagic || version != kCheckpointVersion) {
        throw std::runtime_error("Unsupported checkpoint format: " + path);
    }

    int32_t vocab_size = 0;
    int32_t d_model = 0;
    int32_t d_ff = 0;
    int32_t n_heads = 0;
    int32_t seq_len = 0;
    int32_t n_layers = 0;
    int32_t batch_size = 0;
    float learning_rate = 0.0f;
    float adam_beta1 = 0.0f;
    float adam_beta2 = 0.0f;
    float adam_epsilon = 0.0f;
    float weight_decay = 0.0f;
    float max_grad_norm = 0.0f;
    int32_t gradient_accumulation_steps = 0;
    int32_t lr_schedule = 0;
    int32_t warmup_steps = 0;
    int32_t lr_decay_steps = 0;
    float min_learning_rate = 0.0f;
    int64_t optimizer_step = 0;

    read_binary(in, vocab_size);
    read_binary(in, d_model);
    read_binary(in, d_ff);
    read_binary(in, n_heads);
    read_binary(in, seq_len);
    read_binary(in, n_layers);
    read_binary(in, batch_size);
    read_binary(in, learning_rate);
    read_binary(in, adam_beta1);
    read_binary(in, adam_beta2);
    read_binary(in, adam_epsilon);
    read_binary(in, weight_decay);
    read_binary(in, max_grad_norm);
    read_binary(in, gradient_accumulation_steps);
    read_binary(in, lr_schedule);
    read_binary(in, warmup_steps);
    read_binary(in, lr_decay_steps);
    read_binary(in, min_learning_rate);
    read_binary(in, optimizer_step);
    require_stream_ok(in, path);

    if (lr_schedule < 0 || lr_schedule > static_cast<int32_t>(LearningRateSchedule::WarmupCosine)) {
        throw std::runtime_error("Checkpoint contains an unsupported learning-rate schedule: " + path);
    }

    TransformerConfig config;
    config.architecture = make_gpt_style_architecture();
    config.vocab_size = vocab_size;
    config.d_model = d_model;
    config.d_ff = d_ff;
    config.n_heads = n_heads;
    config.seq_len = seq_len;
    config.n_layers = n_layers;
    config.batch_size = batch_size;
    config.learning_rate = learning_rate;
    config.adam_beta1 = adam_beta1;
    config.adam_beta2 = adam_beta2;
    config.adam_epsilon = adam_epsilon;
    config.weight_decay = weight_decay;
    config.max_grad_norm = max_grad_norm;
    config.gradient_accumulation_steps = gradient_accumulation_steps;
    config.lr_schedule = static_cast<LearningRateSchedule>(lr_schedule);
    config.warmup_steps = warmup_steps;
    config.lr_decay_steps = lr_decay_steps;
    config.min_learning_rate = min_learning_rate;
    return config;
}

std::unique_ptr<IModelRuntime> create_model_runtime(
    const TransformerConfig& config,
    cpt::linalg::LinalgRuntime* linalg_runtime) {
    return std::make_unique<DecoderOnlyModelRuntime>(config, linalg_runtime);
}
