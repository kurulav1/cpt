#ifndef CPT_LLM_TRANSFORMER_H
#define CPT_LLM_TRANSFORMER_H

#include "model_config.h"

#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class IModelRuntime;

namespace cpt::linalg {
class LinalgRuntime;
}

enum class LearningRateSchedule {
    Constant,
    WarmupCosine,
};

enum class PrecisionPolicy {
    Fp32Pedantic,
    Tf32,
    Bf16,
    Fp16,
};

struct Tensor {
    float* data = nullptr;
    size_t size = 0;
    bool on_device = false;

    Tensor() = default;
    Tensor(size_t size_, bool on_device_ = false);
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    void allocate(size_t size_, bool on_device_ = false);
    void free();
    void copy_from_host(const float* src, size_t count);
    void copy_to_host(float* dst, size_t count) const;
};

struct TransformerConfig {
    ArchitectureConfig architecture;
    int vocab_size = 0;
    int d_model = 0;
    int d_ff = 0;
    int n_heads = 0;
    int seq_len = 0;
    int n_layers = 0;
    int batch_size = 0;
    float learning_rate = 1e-3f;
    float adam_beta1 = 0.9f;
    float adam_beta2 = 0.999f;
    float adam_epsilon = 1e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;
    int gradient_accumulation_steps = 1;
    bool cuda_output_head = false;
    bool cuda_ffn = false;
    bool cuda_attention_output = false;
    bool cuda_qkv = false;
    bool cuda_attention_core = false;
    bool cuda_layernorm = false;
    bool cuda_embeddings = false;
    bool cuda_optimizer = false;
    PrecisionPolicy precision_policy = PrecisionPolicy::Fp32Pedantic;
    int tensor_parallel_size = 1;
    std::vector<int> device_ids;
    int linalg_host_workers = 0;
    size_t linalg_workspace_bytes = 0;
    int data_parallel_size = 1;
    int data_parallel_rank = 0;
    std::string collective_backend = "filesystem";
    std::string distributed_sync_dir;
    int distributed_timeout_ms = 300000;
    LearningRateSchedule lr_schedule = LearningRateSchedule::Constant;
    int warmup_steps = 0;
    int lr_decay_steps = 0;
    float min_learning_rate = 0.0f;
};

class Transformer {
public:
    explicit Transformer(const TransformerConfig& config, cpt::linalg::LinalgRuntime* linalg_runtime = nullptr);
    ~Transformer();

    void init_parameters();
    void load_checkpoint(const std::string& path);
    void save_checkpoint(const std::string& path) const;
    float eval_loss(const std::vector<int>& input_ids, const std::vector<int>& target_ids);
    void next_token_logits(const std::vector<int>& input_ids, int position, std::vector<float>& logits);
    float train_step(const std::vector<int>& input_ids, const std::vector<int>& target_ids);
    float current_learning_rate() const;
    bool just_applied_update() const;
    int accumulation_step() const;
    int gradient_accumulation_steps() const;
    int64_t step() const;

private:
    TransformerConfig config_;
    std::unique_ptr<IModelRuntime> runtime_;
};

#endif // CPT_LLM_TRANSFORMER_H
