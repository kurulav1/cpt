#ifndef CPT_LLM_MODEL_RUNTIME_H
#define CPT_LLM_MODEL_RUNTIME_H

#include "transformer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class IEmbeddingRuntime {
public:
    virtual ~IEmbeddingRuntime() = default;
    virtual void init_parameters() = 0;
    virtual void encode(const std::vector<int>& input_ids, std::vector<float>& output) = 0;
    virtual void zero_gradients() = 0;
    virtual void backward(const std::vector<int>& input_ids, const std::vector<float>& grad_output) = 0;
    virtual void append_gradient_views(std::vector<std::vector<float>*>& grads) = 0;
    virtual void apply_gradients(float learning_rate, int64_t step) = 0;
};

class IBlockRuntime {
public:
    virtual ~IBlockRuntime() = default;
    virtual void init_parameters() = 0;
    virtual void forward(const std::vector<float>& input, std::vector<float>& output) = 0;
    virtual void zero_gradients() = 0;
    virtual void backward(const std::vector<float>& grad_output, std::vector<float>& grad_input) = 0;
    virtual void append_gradient_views(std::vector<std::vector<float>*>& grads) = 0;
    virtual void apply_gradients(float learning_rate, int64_t step) = 0;
};

class IOutputHeadRuntime {
public:
    virtual ~IOutputHeadRuntime() = default;
    virtual void init_parameters() = 0;
    virtual void project(const std::vector<float>& hidden, std::vector<float>& logits) = 0;
    virtual bool supports_device_cross_entropy() const = 0;
    virtual void project_for_device_cross_entropy(const std::vector<float>& hidden) = 0;
    virtual float device_cross_entropy_loss(const std::vector<int>& target_ids) = 0;
    virtual float device_cross_entropy_loss_and_backward(const std::vector<int>& target_ids, std::vector<float>& grad_hidden) = 0;
    virtual void zero_gradients() = 0;
    virtual void backward(const std::vector<float>& grad_output, std::vector<float>& grad_hidden) = 0;
    virtual void append_gradient_views(std::vector<std::vector<float>*>& grads) = 0;
    virtual void apply_gradients(float learning_rate, int64_t step) = 0;
};

class IModelRuntime {
public:
    virtual ~IModelRuntime() = default;
    virtual void init_parameters() = 0;
    virtual void load_checkpoint(const std::string& path) = 0;
    virtual void save_checkpoint(const std::string& path) const = 0;
    virtual float eval_loss(const std::vector<int>& input_ids, const std::vector<int>& target_ids) = 0;
    virtual void next_token_logits(const std::vector<int>& input_ids, int position, std::vector<float>& logits) = 0;
    virtual float train_step(const std::vector<int>& input_ids, const std::vector<int>& target_ids) = 0;
    virtual float current_learning_rate() const = 0;
    virtual bool just_applied_update() const = 0;
    virtual int accumulation_step() const = 0;
    virtual int gradient_accumulation_steps() const = 0;
    virtual int64_t step() const = 0;
};

TransformerConfig load_transformer_config_from_checkpoint(const std::string& path);
std::unique_ptr<IModelRuntime> create_model_runtime(
    const TransformerConfig& config,
    cpt::linalg::LinalgRuntime* linalg_runtime = nullptr);

#endif // CPT_LLM_MODEL_RUNTIME_H
