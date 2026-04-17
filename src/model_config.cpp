#include "model_config.h"

#include <stdexcept>

namespace {

template <typename T>
[[noreturn]] void throw_invalid_value(const char* category, const T& value) {
    throw std::invalid_argument(std::string("Unsupported ") + category + ": " + value);
}

} // namespace

std::string to_string(ModelFamily value) {
    switch (value) {
    case ModelFamily::DecoderOnly: return "decoder_only";
    case ModelFamily::EncoderOnly: return "encoder_only";
    case ModelFamily::EncoderDecoder: return "encoder_decoder";
    case ModelFamily::StateSpace: return "state_space";
    case ModelFamily::Mixer: return "mixer";
    case ModelFamily::Custom: return "custom";
    }
    return "unknown";
}

std::string to_string(AttentionType value) {
    switch (value) {
    case AttentionType::MultiHead: return "mha";
    case AttentionType::MultiQuery: return "mqa";
    case AttentionType::GroupedQuery: return "gqa";
    case AttentionType::None: return "none";
    }
    return "unknown";
}

std::string to_string(NormType value) {
    switch (value) {
    case NormType::LayerNorm: return "layernorm";
    case NormType::RMSNorm: return "rmsnorm";
    case NormType::ScaleNorm: return "scalenorm";
    case NormType::None: return "none";
    }
    return "unknown";
}

std::string to_string(PositionalEncodingType value) {
    switch (value) {
    case PositionalEncodingType::LearnedAbsolute: return "learned";
    case PositionalEncodingType::Sinusoidal: return "sinusoidal";
    case PositionalEncodingType::Rotary: return "rope";
    case PositionalEncodingType::Alibi: return "alibi";
    case PositionalEncodingType::None: return "none";
    }
    return "unknown";
}

std::string to_string(ActivationType value) {
    switch (value) {
    case ActivationType::Gelu: return "gelu";
    case ActivationType::Silu: return "silu";
    case ActivationType::Swiglu: return "swiglu";
    case ActivationType::Relu: return "relu";
    }
    return "unknown";
}

ModelFamily parse_model_family(const std::string& value) {
    if (value == "decoder" || value == "decoder_only" || value == "causal") return ModelFamily::DecoderOnly;
    if (value == "encoder" || value == "encoder_only" || value == "bidirectional") return ModelFamily::EncoderOnly;
    if (value == "encoder_decoder" || value == "seq2seq") return ModelFamily::EncoderDecoder;
    if (value == "state_space" || value == "ssm" || value == "mamba") return ModelFamily::StateSpace;
    if (value == "mixer" || value == "mlp_mixer") return ModelFamily::Mixer;
    if (value == "custom") return ModelFamily::Custom;
    throw_invalid_value("model family", value);
}

AttentionType parse_attention_type(const std::string& value) {
    if (value == "mha" || value == "multi_head") return AttentionType::MultiHead;
    if (value == "mqa" || value == "multi_query") return AttentionType::MultiQuery;
    if (value == "gqa" || value == "grouped_query") return AttentionType::GroupedQuery;
    if (value == "none") return AttentionType::None;
    throw_invalid_value("attention type", value);
}

NormType parse_norm_type(const std::string& value) {
    if (value == "layernorm" || value == "layer_norm") return NormType::LayerNorm;
    if (value == "rmsnorm" || value == "rms_norm") return NormType::RMSNorm;
    if (value == "scalenorm" || value == "scale_norm") return NormType::ScaleNorm;
    if (value == "none") return NormType::None;
    throw_invalid_value("norm type", value);
}

PositionalEncodingType parse_positional_encoding_type(const std::string& value) {
    if (value == "learned" || value == "learned_absolute") return PositionalEncodingType::LearnedAbsolute;
    if (value == "sinusoidal") return PositionalEncodingType::Sinusoidal;
    if (value == "rope" || value == "rotary") return PositionalEncodingType::Rotary;
    if (value == "alibi") return PositionalEncodingType::Alibi;
    if (value == "none") return PositionalEncodingType::None;
    throw_invalid_value("positional encoding type", value);
}

ActivationType parse_activation_type(const std::string& value) {
    if (value == "gelu") return ActivationType::Gelu;
    if (value == "silu") return ActivationType::Silu;
    if (value == "swiglu") return ActivationType::Swiglu;
    if (value == "relu") return ActivationType::Relu;
    throw_invalid_value("activation type", value);
}

ArchitectureConfig make_gpt_style_architecture() {
    return ArchitectureConfig{};
}

ArchitectureConfig make_llama_style_architecture() {
    ArchitectureConfig config;
    config.family = ModelFamily::DecoderOnly;
    config.attention = AttentionType::GroupedQuery;
    config.norm = NormType::RMSNorm;
    config.positional_encoding = PositionalEncodingType::Rotary;
    config.activation = ActivationType::Swiglu;
    config.kv_heads = 0;
    config.use_bias = false;
    config.causal = true;
    return config;
}

ArchitectureConfig make_bert_style_architecture() {
    ArchitectureConfig config;
    config.family = ModelFamily::EncoderOnly;
    config.attention = AttentionType::MultiHead;
    config.norm = NormType::LayerNorm;
    config.positional_encoding = PositionalEncodingType::LearnedAbsolute;
    config.activation = ActivationType::Gelu;
    config.use_bias = true;
    config.causal = false;
    return config;
}

ArchitectureConfig make_t5_style_architecture() {
    ArchitectureConfig config;
    config.family = ModelFamily::EncoderDecoder;
    config.attention = AttentionType::MultiHead;
    config.norm = NormType::RMSNorm;
    config.positional_encoding = PositionalEncodingType::None;
    config.activation = ActivationType::Relu;
    config.use_bias = false;
    config.causal = true;
    return config;
}

ArchitectureConfig make_mamba_style_architecture() {
    ArchitectureConfig config;
    config.family = ModelFamily::StateSpace;
    config.attention = AttentionType::None;
    config.norm = NormType::RMSNorm;
    config.positional_encoding = PositionalEncodingType::None;
    config.activation = ActivationType::Silu;
    config.use_bias = false;
    config.causal = true;
    return config;
}

void apply_architecture_preset(const std::string& preset, ArchitectureConfig& config) {
    if (preset == "gpt" || preset == "gpt2" || preset == "decoder") {
        config = make_gpt_style_architecture();
        return;
    }
    if (preset == "llama") {
        config = make_llama_style_architecture();
        return;
    }
    if (preset == "bert") {
        config = make_bert_style_architecture();
        return;
    }
    if (preset == "t5") {
        config = make_t5_style_architecture();
        return;
    }
    if (preset == "mamba") {
        config = make_mamba_style_architecture();
        return;
    }
    throw_invalid_value("architecture preset", preset);
}

std::string architecture_summary(const ArchitectureConfig& config) {
    std::string summary = to_string(config.family);
    summary += ", attention=" + to_string(config.attention);
    summary += ", norm=" + to_string(config.norm);
    summary += ", pos=" + to_string(config.positional_encoding);
    summary += ", activation=" + to_string(config.activation);
    summary += ", bias=" + std::string(config.use_bias ? "on" : "off");
    summary += ", causal=" + std::string(config.causal ? "true" : "false");
    if (config.kv_heads > 0) {
        summary += ", kv_heads=" + std::to_string(config.kv_heads);
    }
    return summary;
}

bool architecture_supported_by_current_transformer(const ArchitectureConfig& config, std::string& reason) {
    if (config.family != ModelFamily::DecoderOnly) {
        reason = "current kernels only implement decoder-only blocks";
        return false;
    }
    if (config.attention != AttentionType::MultiHead) {
        reason = "current kernels only implement multi-head attention";
        return false;
    }
    if (config.norm != NormType::LayerNorm) {
        reason = "current kernels only implement layer norm";
        return false;
    }
    if (config.positional_encoding != PositionalEncodingType::LearnedAbsolute) {
        reason = "current kernels only implement learned absolute position embeddings";
        return false;
    }
    if (config.activation != ActivationType::Gelu) {
        reason = "current kernels only implement GELU in the feed-forward block";
        return false;
    }
    if (!config.use_bias) {
        reason = "current kernels assume FFN bias parameters are present";
        return false;
    }
    if (!config.causal) {
        reason = "current attention path is only intended for causal next-token training";
        return false;
    }
    if (config.kv_heads > 0) {
        reason = "current kernels do not implement grouped or multi-query key/value heads";
        return false;
    }
    reason.clear();
    return true;
}
