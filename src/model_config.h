#ifndef CPT_LLM_MODEL_CONFIG_H
#define CPT_LLM_MODEL_CONFIG_H

#include <string>

enum class ModelFamily {
    DecoderOnly,
    EncoderOnly,
    EncoderDecoder,
    StateSpace,
    Mixer,
    Custom
};

enum class AttentionType {
    MultiHead,
    MultiQuery,
    GroupedQuery,
    None
};

enum class NormType {
    LayerNorm,
    RMSNorm,
    ScaleNorm,
    None
};

enum class PositionalEncodingType {
    LearnedAbsolute,
    Sinusoidal,
    Rotary,
    Alibi,
    None
};

enum class ActivationType {
    Gelu,
    Silu,
    Swiglu,
    Relu
};

struct ArchitectureConfig {
    ModelFamily family = ModelFamily::DecoderOnly;
    AttentionType attention = AttentionType::MultiHead;
    NormType norm = NormType::LayerNorm;
    PositionalEncodingType positional_encoding = PositionalEncodingType::LearnedAbsolute;
    ActivationType activation = ActivationType::Gelu;
    int kv_heads = 0;
    bool use_bias = true;
    bool causal = true;
};

std::string to_string(ModelFamily value);
std::string to_string(AttentionType value);
std::string to_string(NormType value);
std::string to_string(PositionalEncodingType value);
std::string to_string(ActivationType value);

ModelFamily parse_model_family(const std::string& value);
AttentionType parse_attention_type(const std::string& value);
NormType parse_norm_type(const std::string& value);
PositionalEncodingType parse_positional_encoding_type(const std::string& value);
ActivationType parse_activation_type(const std::string& value);

ArchitectureConfig make_gpt_style_architecture();
ArchitectureConfig make_llama_style_architecture();
ArchitectureConfig make_bert_style_architecture();
ArchitectureConfig make_t5_style_architecture();
ArchitectureConfig make_mamba_style_architecture();

void apply_architecture_preset(const std::string& preset, ArchitectureConfig& config);
std::string architecture_summary(const ArchitectureConfig& config);
bool architecture_supported_by_current_transformer(const ArchitectureConfig& config, std::string& reason);

#endif // CPT_LLM_MODEL_CONFIG_H
