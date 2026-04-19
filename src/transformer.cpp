#include "transformer.h"
#include "model_runtime.h"

#include "linalg/linalg.h"

#include <cstdlib>
#include <utility>

Tensor::Tensor(size_t size_, bool on_device_) {
    allocate(size_, on_device_);
}

Tensor::Tensor(Tensor&& other) noexcept
    : data(other.data), size(other.size), on_device(other.on_device) {
    other.data = nullptr;
    other.size = 0;
    other.on_device = false;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        free();
        data = other.data;
        size = other.size;
        on_device = other.on_device;
        other.data = nullptr;
        other.size = 0;
        other.on_device = false;
    }
    return *this;
}

Tensor::~Tensor() {
    free();
}

void Tensor::allocate(size_t size_, bool on_device_) {
    free();
    size = size_;
    on_device = on_device_;
    if (size == 0) return;

    if (on_device) {
        cpt::linalg::device_malloc(reinterpret_cast<void**>(&data), size * sizeof(float));
    } else {
        data = static_cast<float*>(std::malloc(size * sizeof(float)));
    }
}

void Tensor::free() {
    if (!data) return;
    if (on_device) {
        cpt::linalg::device_free(data);
    } else {
        std::free(data);
    }
    data = nullptr;
    size = 0;
    on_device = false;
}

void Tensor::copy_from_host(const float* src, size_t count) {
    if (!on_device || count > size) return;
    cpt::linalg::copy_host_to_device(data, src, count * sizeof(float));
}

void Tensor::copy_to_host(float* dst, size_t count) const {
    if (!on_device || count > size) return;
    cpt::linalg::copy_device_to_host(dst, data, count * sizeof(float));
}

Transformer::Transformer(const TransformerConfig& config, cpt::linalg::LinalgRuntime* linalg_runtime)
    : config_(config), runtime_(create_model_runtime(config_, linalg_runtime)) {
}

Transformer::~Transformer() = default;

void Transformer::init_parameters() {
    runtime_->init_parameters();
}

void Transformer::load_checkpoint(const std::string& path) {
    runtime_->load_checkpoint(path);
}

void Transformer::save_checkpoint(const std::string& path) const {
    runtime_->save_checkpoint(path);
}

float Transformer::eval_loss(const std::vector<int>& input_ids, const std::vector<int>& target_ids) {
    return runtime_->eval_loss(input_ids, target_ids);
}

void Transformer::next_token_logits(const std::vector<int>& input_ids, int position, std::vector<float>& logits) {
    runtime_->next_token_logits(input_ids, position, logits);
}

float Transformer::train_step(const std::vector<int>& input_ids, const std::vector<int>& target_ids) {
    return runtime_->train_step(input_ids, target_ids);
}

float Transformer::current_learning_rate() const {
    return runtime_->current_learning_rate();
}

bool Transformer::just_applied_update() const {
    return runtime_->just_applied_update();
}

int Transformer::accumulation_step() const {
    return runtime_->accumulation_step();
}

int Transformer::gradient_accumulation_steps() const {
    return runtime_->gradient_accumulation_steps();
}

int64_t Transformer::step() const {
    return runtime_->step();
}
