#include "data_loader.h"
#include "dataset_metadata.h"
#include "linalg/linalg.h"
#include "model_config.h"
#include "model_runtime.h"
#include "transformer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::cout
        << "Usage:\n"
        << "  cpt_llm --dataset <path-or-metadata.json> [options]\n\n"
        << "Dataset options:\n"
        << "  --dataset <path>                    Dataset binary/text path or metadata json\n"
        << "  --format <bytes|u16|u32|text_ids>   Dataset token format\n"
        << "  --split <train|val>                 Dataset split to sample from (default: train)\n"
        << "  --train-fraction <value>            Fraction reserved for train split (default: 0.95)\n"
        << "  --prefetch-batches <count>          Background data batches to prefetch (default: 0)\n"
        << "  --data-seed <count>                 Batch sampling seed (default: 1234 + data-parallel rank)\n"
        << "  --vocab-size <count>                Override derived or metadata vocabulary size\n\n"
        << "Model size options:\n"
        << "  --seq-len <count>                   Sequence length (default: 64)\n"
        << "  --batch-size <count>                Batch size (default: 4)\n"
        << "  --d-model <count>                   Model width (default: 128)\n"
        << "  --d-ff <count>                      Feed-forward width (default: 512)\n"
        << "  --heads <count>                     Attention heads (default: 4)\n"
        << "  --layers <count>                    Number of blocks (default: 1)\n"
        << "  --learning-rate <value>             Learning rate (default: 1e-3)\n"
        << "  --lr-schedule <constant|warmup_cosine>\n"
        << "                                      Learning rate schedule (default: constant)\n"
        << "  --warmup-steps <count>              Warmup steps for scheduled LR (default: 0)\n"
        << "  --lr-decay-steps <count>            Cosine decay horizon for warmup_cosine\n"
        << "  --min-learning-rate <value>         Minimum LR reached by warmup_cosine (default: 0.0)\n"
        << "  --adam-beta1 <value>                AdamW beta1 (default: 0.9)\n"
        << "  --adam-beta2 <value>                AdamW beta2 (default: 0.999)\n"
        << "  --adam-eps <value>                  AdamW epsilon (default: 1e-8)\n"
        << "  --weight-decay <value>              AdamW weight decay (default: 0.01)\n"
        << "  --max-grad-norm <value>             Whole-model gradient clipping norm (default: 1.0, <=0 disables)\n"
        << "  --grad-accum <count>                Microbatches per optimizer step (default: 1)\n"
        << "  --cuda-output-head                  Use CUDA kernels for output-head projection/backward\n"
        << "  --cuda-ffn                          Use CUDA/cuBLAS for transformer feed-forward blocks\n"
        << "  --cuda-attn-output                  Use CUDA/cuBLAS for transformer attention output projections\n"
        << "  --cuda-qkv                          Use CUDA/cuBLAS for transformer Q/K/V projections\n"
        << "  --cuda-attention-core               Use CUDA for causal attention scores/softmax/value path\n"
        << "  --cuda-layernorm                    Use CUDA LayerNorm forward/backward\n"
        << "  --cuda-embeddings                   Use CUDA token/position embedding forward/backward\n"
        << "  --cuda-optimizer                    Use CUDA AdamW parameter updates\n"
        << "  --precision <fp32_pedantic|tf32|bf16|fp16>\n"
        << "                                      Linalg math policy (default: fp32_pedantic)\n"
        << "  --tensor-parallel-size <count>      Local tensor parallel size (default: 1)\n"
        << "  --device-ids <ids>                  Comma-separated CUDA device ids\n"
        << "  --linalg-host-workers <count>       Host workers reserved by linalg planner (default: auto)\n"
        << "  --linalg-workspace-bytes <count>    Device workspace bytes to reserve per CUDA worker\n"
        << "  --data-parallel-size <count>        Distributed data-parallel ranks (default: 1)\n"
        << "  --data-parallel-rank <count>        This process rank for data-parallel sync (default: 0)\n"
        << "  --collective-backend <filesystem>  Backend for data-parallel collectives (default: filesystem)\n"
        << "  --dist-sync-dir <path>              Shared directory for gradient synchronization\n"
        << "  --dist-timeout-ms <count>           Gradient sync timeout in milliseconds (default: 300000)\n"
        << "  --steps <count>                     Number of optimizer steps (default: 100)\n\n"
        << "Checkpoint options:\n"
        << "  --checkpoint-in <path>              Resume trainer state from checkpoint\n"
        << "  --checkpoint-out <path>             Save trainer state at the end\n"
        << "  --checkpoint-every <count>          Save periodic checkpoints every N steps\n"
        << "  --best-checkpoint-out <path>        Save checkpoint when validation reaches a new best loss\n\n"
        << "Validation options:\n"
        << "  --validate-every <count>            Run validation every N training steps\n"
        << "  --val-steps <count>                 Number of validation batches to average (default: 4)\n\n"
        << "Generation options:\n"
        << "  --generate                          Sample from the final or loaded model\n"
        << "  --prompt <text>                     Byte prompt for bytes-format generation\n"
        << "  --prompt-ids <ids>                  Comma or whitespace separated token-id prompt\n"
        << "  --max-new-tokens <count>            Tokens to sample (default: 64)\n"
        << "  --temperature <value>               Sampling temperature; 0 means greedy (default: 1.0)\n"
        << "  --top-k <count>                     Limit sampling to top K logits; 0 disables (default: 0)\n"
        << "  --sample-seed <count>               Sampling RNG seed (default: 1234)\n\n"
        << "Architecture options:\n"
        << "  --arch <gpt|gpt2|llama|bert|t5|mamba>\n"
        << "                                      Apply a named architecture preset\n"
        << "  --family <decoder|encoder|encoder_decoder|state_space|mixer|custom>\n"
        << "  --attention <mha|mqa|gqa|none>\n"
        << "  --norm <layernorm|rmsnorm|scalenorm|none>\n"
        << "  --pos-enc <learned|sinusoidal|rope|alibi|none>\n"
        << "  --activation <gelu|silu|swiglu|relu>\n"
        << "  --kv-heads <count>                  Key/value heads for MQA or GQA variants\n"
        << "  --no-bias                           Disable bias terms in architecture metadata\n"
        << "  --non-causal                        Mark architecture as bidirectional/non-causal\n"
        << "  --help                              Show this message\n";
}

DatasetFormat parse_dataset_format_cli(const std::string& value) {
    if (value == "bytes") return DatasetFormat::Bytes;
    if (value == "u16") return DatasetFormat::UInt16;
    if (value == "u32") return DatasetFormat::UInt32;
    if (value == "text_ids") return DatasetFormat::TextTokenIds;
    throw std::invalid_argument("Unsupported dataset format: " + value);
}

DatasetSplit parse_dataset_split(const std::string& value) {
    if (value == "train") return DatasetSplit::Train;
    if (value == "val") return DatasetSplit::Validation;
    throw std::invalid_argument("Unsupported dataset split: " + value);
}

std::string dataset_format_name(DatasetFormat format) {
    switch (format) {
    case DatasetFormat::Bytes: return "bytes";
    case DatasetFormat::UInt16: return "u16";
    case DatasetFormat::UInt32: return "u32";
    case DatasetFormat::TextTokenIds: return "text_ids";
    }
    return "unknown";
}

LearningRateSchedule parse_learning_rate_schedule(const std::string& value) {
    if (value == "constant") return LearningRateSchedule::Constant;
    if (value == "warmup_cosine") return LearningRateSchedule::WarmupCosine;
    throw std::invalid_argument("Unsupported learning rate schedule: " + value);
}

std::string learning_rate_schedule_name(LearningRateSchedule schedule) {
    switch (schedule) {
    case LearningRateSchedule::Constant: return "constant";
    case LearningRateSchedule::WarmupCosine: return "warmup_cosine";
    }
    return "unknown";
}

PrecisionPolicy parse_precision_policy(const std::string& value) {
    if (value == "fp32_pedantic") return PrecisionPolicy::Fp32Pedantic;
    if (value == "tf32") return PrecisionPolicy::Tf32;
    if (value == "bf16") return PrecisionPolicy::Bf16;
    if (value == "fp16") return PrecisionPolicy::Fp16;
    throw std::invalid_argument("Unsupported precision policy: " + value);
}

std::string precision_policy_name(PrecisionPolicy policy) {
    switch (policy) {
    case PrecisionPolicy::Fp32Pedantic: return "fp32_pedantic";
    case PrecisionPolicy::Tf32: return "tf32";
    case PrecisionPolicy::Bf16: return "bf16";
    case PrecisionPolicy::Fp16: return "fp16";
    }
    return "unknown";
}

cpt::linalg::MathPolicy to_linalg_math_policy(PrecisionPolicy policy) {
    switch (policy) {
    case PrecisionPolicy::Fp32Pedantic:
        return cpt::linalg::MathPolicy::Fp32Pedantic;
    case PrecisionPolicy::Tf32:
        return cpt::linalg::MathPolicy::Tf32;
    case PrecisionPolicy::Bf16:
        return cpt::linalg::MathPolicy::Bf16;
    case PrecisionPolicy::Fp16:
        return cpt::linalg::MathPolicy::Fp16;
    }
    return cpt::linalg::MathPolicy::Fp32Pedantic;
}

std::vector<int> parse_device_ids(const std::string& value) {
    std::vector<int> ids;
    std::stringstream stream(value);
    std::string part;
    while (std::getline(stream, part, ',')) {
        if (part.empty()) {
            throw std::invalid_argument("device-ids cannot contain empty entries.");
        }
        ids.push_back(std::stoi(part));
    }
    if (ids.empty()) {
        throw std::invalid_argument("device-ids must contain at least one id.");
    }
    return ids;
}

std::vector<int> parse_prompt_ids(const std::string& value) {
    std::string normalized = value;
    std::replace(normalized.begin(), normalized.end(), ',', ' ');

    std::vector<int> ids;
    std::stringstream stream(normalized);
    std::string part;
    while (stream >> part) {
        ids.push_back(std::stoi(part));
    }
    return ids;
}

std::vector<int> bytes_from_prompt(const std::string& prompt) {
    std::vector<int> ids;
    ids.reserve(prompt.size());
    for (unsigned char ch : prompt) {
        ids.push_back(static_cast<int>(ch));
    }
    return ids;
}

std::vector<int> build_generation_batch(
    const std::vector<int>& tokens,
    const TransformerConfig& config,
    int& position) {
    if (tokens.empty()) {
        throw std::invalid_argument("Generation requires a non-empty prompt.");
    }

    const int context_len = std::min<int>(config.seq_len, static_cast<int>(tokens.size()));
    const int start = static_cast<int>(tokens.size()) - context_len;
    position = context_len - 1;

    std::vector<int> input_ids(static_cast<size_t>(config.batch_size) * config.seq_len, 0);
    for (int batch = 0; batch < config.batch_size; ++batch) {
        const size_t batch_offset = static_cast<size_t>(batch) * config.seq_len;
        for (int pos = 0; pos < context_len; ++pos) {
            input_ids[batch_offset + pos] = tokens[static_cast<size_t>(start + pos)];
        }
    }
    return input_ids;
}

int sample_next_token(
    const std::vector<float>& logits,
    float temperature,
    int top_k,
    std::mt19937& rng) {
    if (logits.empty()) {
        throw std::runtime_error("Cannot sample from an empty logits vector.");
    }
    if (temperature == 0.0f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    const int vocab_size = static_cast<int>(logits.size());
    std::vector<int> indices(static_cast<size_t>(vocab_size));
    for (int idx = 0; idx < vocab_size; ++idx) {
        indices[static_cast<size_t>(idx)] = idx;
    }

    if (top_k > 0 && top_k < vocab_size) {
        std::partial_sort(
            indices.begin(),
            indices.begin() + top_k,
            indices.end(),
            [&](int lhs, int rhs) {
                return logits[static_cast<size_t>(lhs)] > logits[static_cast<size_t>(rhs)];
            });
        indices.resize(static_cast<size_t>(top_k));
    }

    float max_logit = -std::numeric_limits<float>::infinity();
    for (int index : indices) {
        max_logit = std::max(max_logit, logits[static_cast<size_t>(index)]);
    }

    std::vector<double> weights;
    weights.reserve(indices.size());
    for (int index : indices) {
        const float shifted = (logits[static_cast<size_t>(index)] - max_logit) / temperature;
        const double weight = std::exp(static_cast<double>(shifted));
        if (!std::isfinite(weight)) {
            throw std::runtime_error("Non-finite sampling weight encountered.");
        }
        weights.push_back(weight);
    }

    std::discrete_distribution<int> distribution(weights.begin(), weights.end());
    return indices[static_cast<size_t>(distribution(rng))];
}

void validate_prompt_tokens(const std::vector<int>& tokens, int vocab_size) {
    for (int token : tokens) {
        if (token < 0 || token >= vocab_size) {
            throw std::invalid_argument("Prompt token id is outside the configured vocabulary.");
        }
    }
}

std::vector<int> generate_tokens(
    Transformer& model,
    const TransformerConfig& config,
    std::vector<int> tokens,
    int max_new_tokens,
    float temperature,
    int top_k,
    std::uint32_t sample_seed) {
    validate_prompt_tokens(tokens, config.vocab_size);
    std::mt19937 rng(sample_seed);
    std::vector<float> logits;

    for (int step = 0; step < max_new_tokens; ++step) {
        int position = 0;
        std::vector<int> input_ids = build_generation_batch(tokens, config, position);
        model.next_token_logits(input_ids, position, logits);
        const int next_token = sample_next_token(logits, temperature, top_k, rng);
        if (next_token < 0 || next_token >= config.vocab_size) {
            throw std::runtime_error("Sampled token id is outside the configured vocabulary.");
        }
        tokens.push_back(next_token);
    }

    return tokens;
}

void print_generated_tokens(const std::vector<int>& tokens, DatasetFormat format) {
    if (format == DatasetFormat::Bytes) {
        std::cout << "Generated text:\n";
        for (int token : tokens) {
            std::cout << static_cast<char>(static_cast<unsigned char>(token));
        }
        std::cout << "\n";
        return;
    }

    std::cout << "Generated token ids:\n";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i != 0) {
            std::cout << ' ';
        }
        std::cout << tokens[i];
    }
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        DataLoaderConfig data_config;
        TransformerConfig model_config;
        model_config.architecture = make_gpt_style_architecture();
        model_config.d_model = 128;
        model_config.d_ff = 512;
        model_config.n_heads = 4;
        model_config.n_layers = 1;
        model_config.seq_len = 64;
        model_config.batch_size = 4;
        model_config.learning_rate = 1e-3f;

        int steps = 100;
        int vocab_override = 0;
        int checkpoint_every = 0;
        int validate_every = 0;
        int val_steps = 4;
        int max_new_tokens = 64;
        int top_k = 0;
        float temperature = 1.0f;
        std::uint32_t sample_seed = 1234;
        std::string checkpoint_in;
        std::string checkpoint_out;
        std::string best_checkpoint_out;
        std::string prompt;
        std::string prompt_ids_raw;
        bool generate = false;
        bool format_overridden = false;
        bool arch_overridden = false;
        bool steps_overridden = false;
        bool data_seed_overridden = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_value = [&](const std::string& option_name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value for option: " + option_name);
                }
                return argv[++i];
            };

            if (arg == "--help") {
                print_usage();
                return 0;
            }
            if (arg == "--dataset") {
                data_config.dataset_path = require_value(arg);
                continue;
            }
            if (arg == "--format") {
                data_config.format = parse_dataset_format_cli(require_value(arg));
                format_overridden = true;
                continue;
            }
            if (arg == "--split") {
                data_config.split = parse_dataset_split(require_value(arg));
                continue;
            }
            if (arg == "--steps") {
                steps = std::stoi(require_value(arg));
                steps_overridden = true;
                continue;
            }
            if (arg == "--seq-len") {
                model_config.seq_len = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--batch-size") {
                model_config.batch_size = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--d-model") {
                model_config.d_model = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--d-ff") {
                model_config.d_ff = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--heads") {
                model_config.n_heads = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--layers") {
                model_config.n_layers = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--learning-rate") {
                model_config.learning_rate = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--lr-schedule") {
                model_config.lr_schedule = parse_learning_rate_schedule(require_value(arg));
                continue;
            }
            if (arg == "--warmup-steps") {
                model_config.warmup_steps = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--lr-decay-steps") {
                model_config.lr_decay_steps = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--min-learning-rate") {
                model_config.min_learning_rate = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--adam-beta1") {
                model_config.adam_beta1 = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--adam-beta2") {
                model_config.adam_beta2 = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--adam-eps") {
                model_config.adam_epsilon = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--weight-decay") {
                model_config.weight_decay = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--max-grad-norm") {
                model_config.max_grad_norm = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--grad-accum") {
                model_config.gradient_accumulation_steps = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--cuda-output-head") {
                model_config.cuda_output_head = true;
                continue;
            }
            if (arg == "--cuda-ffn") {
                model_config.cuda_ffn = true;
                continue;
            }
            if (arg == "--cuda-attn-output") {
                model_config.cuda_attention_output = true;
                continue;
            }
            if (arg == "--cuda-qkv") {
                model_config.cuda_qkv = true;
                continue;
            }
            if (arg == "--cuda-attention-core") {
                model_config.cuda_attention_core = true;
                continue;
            }
            if (arg == "--cuda-layernorm") {
                model_config.cuda_layernorm = true;
                continue;
            }
            if (arg == "--cuda-embeddings") {
                model_config.cuda_embeddings = true;
                continue;
            }
            if (arg == "--cuda-optimizer") {
                model_config.cuda_optimizer = true;
                continue;
            }
            if (arg == "--precision") {
                model_config.precision_policy = parse_precision_policy(require_value(arg));
                continue;
            }
            if (arg == "--tensor-parallel-size") {
                model_config.tensor_parallel_size = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--device-ids") {
                model_config.device_ids = parse_device_ids(require_value(arg));
                continue;
            }
            if (arg == "--linalg-host-workers") {
                model_config.linalg_host_workers = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--linalg-workspace-bytes") {
                model_config.linalg_workspace_bytes = static_cast<size_t>(std::stoull(require_value(arg)));
                continue;
            }
            if (arg == "--data-parallel-size") {
                model_config.data_parallel_size = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--data-parallel-rank") {
                model_config.data_parallel_rank = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--collective-backend") {
                model_config.collective_backend = require_value(arg);
                continue;
            }
            if (arg == "--dist-sync-dir") {
                model_config.distributed_sync_dir = require_value(arg);
                continue;
            }
            if (arg == "--dist-timeout-ms") {
                model_config.distributed_timeout_ms = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--train-fraction") {
                data_config.train_fraction = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--data-seed") {
                data_config.seed = static_cast<std::uint32_t>(std::stoul(require_value(arg)));
                data_seed_overridden = true;
                continue;
            }
            if (arg == "--prefetch-batches") {
                data_config.prefetch_batches = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--vocab-size") {
                vocab_override = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--arch") {
                apply_architecture_preset(require_value(arg), model_config.architecture);
                arch_overridden = true;
                continue;
            }
            if (arg == "--family") {
                model_config.architecture.family = parse_model_family(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--attention") {
                model_config.architecture.attention = parse_attention_type(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--norm") {
                model_config.architecture.norm = parse_norm_type(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--pos-enc") {
                model_config.architecture.positional_encoding = parse_positional_encoding_type(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--activation") {
                model_config.architecture.activation = parse_activation_type(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--kv-heads") {
                model_config.architecture.kv_heads = std::stoi(require_value(arg));
                arch_overridden = true;
                continue;
            }
            if (arg == "--no-bias") {
                model_config.architecture.use_bias = false;
                arch_overridden = true;
                continue;
            }
            if (arg == "--non-causal") {
                model_config.architecture.causal = false;
                arch_overridden = true;
                continue;
            }
            if (arg == "--checkpoint-in") {
                checkpoint_in = require_value(arg);
                continue;
            }
            if (arg == "--checkpoint-out") {
                checkpoint_out = require_value(arg);
                continue;
            }
            if (arg == "--checkpoint-every") {
                checkpoint_every = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--best-checkpoint-out") {
                best_checkpoint_out = require_value(arg);
                continue;
            }
            if (arg == "--validate-every") {
                validate_every = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--val-steps") {
                val_steps = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--generate") {
                generate = true;
                continue;
            }
            if (arg == "--prompt") {
                prompt = require_value(arg);
                continue;
            }
            if (arg == "--prompt-ids") {
                prompt_ids_raw = require_value(arg);
                continue;
            }
            if (arg == "--max-new-tokens") {
                max_new_tokens = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--temperature") {
                temperature = std::stof(require_value(arg));
                continue;
            }
            if (arg == "--top-k") {
                top_k = std::stoi(require_value(arg));
                continue;
            }
            if (arg == "--sample-seed") {
                sample_seed = static_cast<std::uint32_t>(std::stoul(require_value(arg)));
                continue;
            }

            if (!arg.empty() && arg[0] != '-' && data_config.dataset_path.empty()) {
                data_config.dataset_path = arg;
                continue;
            }

            throw std::invalid_argument("Unknown argument: " + arg);
        }

        if (generate && !steps_overridden) {
            steps = 0;
        }
        if (generate && data_config.dataset_path.empty() && !checkpoint_in.empty()) {
            const TransformerConfig runtime_overrides = model_config;
            model_config = load_transformer_config_from_checkpoint(checkpoint_in);
            model_config.architecture = runtime_overrides.architecture;
            model_config.cuda_output_head = runtime_overrides.cuda_output_head;
            model_config.cuda_ffn = runtime_overrides.cuda_ffn;
            model_config.cuda_attention_output = runtime_overrides.cuda_attention_output;
            model_config.cuda_qkv = runtime_overrides.cuda_qkv;
            model_config.cuda_attention_core = runtime_overrides.cuda_attention_core;
            model_config.cuda_layernorm = runtime_overrides.cuda_layernorm;
            model_config.cuda_embeddings = runtime_overrides.cuda_embeddings;
            model_config.cuda_optimizer = runtime_overrides.cuda_optimizer;
            model_config.precision_policy = runtime_overrides.precision_policy;
            model_config.tensor_parallel_size = runtime_overrides.tensor_parallel_size;
            model_config.device_ids = runtime_overrides.device_ids;
            model_config.linalg_host_workers = runtime_overrides.linalg_host_workers;
            model_config.linalg_workspace_bytes = runtime_overrides.linalg_workspace_bytes;
            model_config.data_parallel_size = runtime_overrides.data_parallel_size;
            model_config.data_parallel_rank = runtime_overrides.data_parallel_rank;
            model_config.collective_backend = runtime_overrides.collective_backend;
            model_config.distributed_sync_dir = runtime_overrides.distributed_sync_dir;
            model_config.distributed_timeout_ms = runtime_overrides.distributed_timeout_ms;
        }

        if (data_config.dataset_path.empty() && !(generate && !checkpoint_in.empty())) {
            print_usage();
            return 1;
        }
        if (steps < 0 || (steps == 0 && !generate)) {
            throw std::invalid_argument("steps must be positive unless --generate is used.");
        }
        if (checkpoint_every < 0) {
            throw std::invalid_argument("checkpoint_every cannot be negative.");
        }
        if (validate_every < 0) {
            throw std::invalid_argument("validate_every cannot be negative.");
        }
        if (val_steps <= 0) {
            throw std::invalid_argument("val_steps must be positive.");
        }
        if (data_config.prefetch_batches < 0) {
            throw std::invalid_argument("prefetch_batches cannot be negative.");
        }
        if (model_config.seq_len <= 0 || model_config.batch_size <= 0) {
            throw std::invalid_argument("seq_len and batch_size must be positive.");
        }
        if (model_config.d_model <= 0 || model_config.d_ff <= 0 || model_config.n_layers <= 0) {
            throw std::invalid_argument("d_model, d_ff, and layers must be positive.");
        }
        if (model_config.n_heads <= 0 || (model_config.d_model % model_config.n_heads) != 0) {
            throw std::invalid_argument("d_model must be divisible by n_heads.");
        }
        if (model_config.architecture.kv_heads < 0) {
            throw std::invalid_argument("kv_heads cannot be negative.");
        }
        if (model_config.architecture.kv_heads > 0 && model_config.architecture.kv_heads > model_config.n_heads) {
            throw std::invalid_argument("kv_heads cannot exceed total attention heads.");
        }
        if (model_config.adam_beta1 <= 0.0f || model_config.adam_beta1 >= 1.0f ||
            model_config.adam_beta2 <= 0.0f || model_config.adam_beta2 >= 1.0f) {
            throw std::invalid_argument("AdamW betas must be in the open interval (0, 1).");
        }
        if (model_config.adam_epsilon <= 0.0f) {
            throw std::invalid_argument("AdamW epsilon must be positive.");
        }
        if (model_config.weight_decay < 0.0f) {
            throw std::invalid_argument("weight_decay cannot be negative.");
        }
        if (model_config.gradient_accumulation_steps <= 0) {
            throw std::invalid_argument("grad_accum must be positive.");
        }
        if (model_config.tensor_parallel_size <= 0) {
            throw std::invalid_argument("tensor_parallel_size must be positive.");
        }
        if (model_config.tensor_parallel_size != 1) {
            throw std::invalid_argument("tensor_parallel_size > 1 is not implemented yet; single-node tensor parallel planning is staged behind the linalg execution layer.");
        }
        if (!model_config.device_ids.empty() && static_cast<int>(model_config.device_ids.size()) < model_config.tensor_parallel_size) {
            throw std::invalid_argument("device_ids must include at least tensor_parallel_size entries.");
        }
        if (model_config.linalg_host_workers < 0) {
            throw std::invalid_argument("linalg_host_workers cannot be negative.");
        }
        if (model_config.data_parallel_size <= 0) {
            throw std::invalid_argument("data_parallel_size must be positive.");
        }
        if (model_config.data_parallel_rank < 0 || model_config.data_parallel_rank >= model_config.data_parallel_size) {
            throw std::invalid_argument("data_parallel_rank must be in [0, data_parallel_size).");
        }
        if (model_config.distributed_timeout_ms <= 0) {
            throw std::invalid_argument("dist_timeout_ms must be positive.");
        }
        if (model_config.data_parallel_size > 1 && model_config.distributed_sync_dir.empty()) {
            throw std::invalid_argument("data_parallel_size > 1 requires --dist-sync-dir.");
        }
        (void)cpt::linalg::parse_collective_backend(model_config.collective_backend);
        if (model_config.precision_policy != PrecisionPolicy::Fp32Pedantic) {
            throw std::invalid_argument("Only fp32_pedantic precision is implemented in the current trainer.");
        }
        if (model_config.learning_rate <= 0.0f) {
            throw std::invalid_argument("learning_rate must be positive.");
        }
        if (model_config.warmup_steps < 0) {
            throw std::invalid_argument("warmup_steps cannot be negative.");
        }
        if (model_config.lr_decay_steps < 0) {
            throw std::invalid_argument("lr_decay_steps cannot be negative.");
        }
        if (model_config.min_learning_rate < 0.0f) {
            throw std::invalid_argument("min_learning_rate cannot be negative.");
        }
        if (model_config.min_learning_rate > model_config.learning_rate) {
            throw std::invalid_argument("min_learning_rate cannot exceed learning_rate.");
        }
        if (model_config.lr_schedule == LearningRateSchedule::WarmupCosine &&
            model_config.lr_decay_steps <= model_config.warmup_steps) {
            throw std::invalid_argument("warmup_cosine requires lr_decay_steps greater than warmup_steps.");
        }
        if (!best_checkpoint_out.empty() && validate_every <= 0) {
            throw std::invalid_argument("best_checkpoint_out requires validate_every > 0.");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument("max_new_tokens cannot be negative.");
        }
        if (temperature < 0.0f) {
            throw std::invalid_argument("temperature cannot be negative.");
        }
        if (top_k < 0) {
            throw std::invalid_argument("top_k cannot be negative.");
        }
        if (!prompt.empty() && !prompt_ids_raw.empty()) {
            throw std::invalid_argument("Use either --prompt or --prompt-ids, not both.");
        }
        if (!data_seed_overridden && model_config.data_parallel_size > 1) {
            data_config.seed += static_cast<std::uint32_t>(model_config.data_parallel_rank);
        }

        cpt::linalg::DistributedContext distributed_context;
        distributed_context.world_size = model_config.data_parallel_size;
        distributed_context.rank = model_config.data_parallel_rank;
        distributed_context.collective_backend = cpt::linalg::parse_collective_backend(model_config.collective_backend);
        distributed_context.sync_dir = model_config.distributed_sync_dir;
        distributed_context.timeout_ms = model_config.distributed_timeout_ms;

        cpt::linalg::RuntimeOptions linalg_options;
        linalg_options.tensor_parallel_size = model_config.tensor_parallel_size;
        linalg_options.device_ids = model_config.device_ids;
        linalg_options.host_worker_count = model_config.linalg_host_workers;
        linalg_options.math_policy = to_linalg_math_policy(model_config.precision_policy);
        linalg_options.distributed = distributed_context;
        const cpt::linalg::ExecutionPlan linalg_plan = cpt::linalg::build_execution_plan(linalg_options);
        std::unique_ptr<cpt::linalg::LinalgRuntime> linalg_runtime = cpt::linalg::create_runtime(linalg_plan);
        if (model_config.linalg_workspace_bytes > 0) {
            linalg_runtime->reserve_all_workspaces(model_config.linalg_workspace_bytes);
        }

        if (!model_config.device_ids.empty()) {
            for (int id : model_config.device_ids) {
                (void)cpt::linalg::make_device_context(id);
            }
            cpt::linalg::set_device(model_config.device_ids.front());
        }

        DatasetMetadata metadata;
        if (!data_config.dataset_path.empty()) {
            metadata = load_dataset_metadata_for_path(data_config.dataset_path);
        }
        if (metadata.found) {
            if (!format_overridden) {
                data_config.format = metadata.format;
            }
            if (vocab_override <= 0 && metadata.vocab_size > 0) {
                model_config.vocab_size = metadata.vocab_size;
            }
            if (data_config.dataset_path.size() >= 5 &&
                data_config.dataset_path.substr(data_config.dataset_path.size() - 5) == ".json") {
                data_config.dataset_path = metadata.dataset_path;
            }
        }

        data_config.seq_len = model_config.seq_len;
        data_config.batch_size = model_config.batch_size;

        std::unique_ptr<DataLoader> loader;
        std::unique_ptr<DataLoader> val_loader;
        if (!data_config.dataset_path.empty()) {
            std::cout << "Loading dataset from " << data_config.dataset_path << "...\n";
            if (metadata.found) {
                std::cout << "Using dataset metadata from " << metadata.metadata_path
                          << " (format=" << dataset_format_name(metadata.format);
                if (!metadata.tokenizer.empty()) {
                    std::cout << ", tokenizer=" << metadata.tokenizer;
                }
                if (metadata.vocab_size > 0) {
                    std::cout << ", vocab=" << metadata.vocab_size;
                }
                std::cout << ")\n";
            }

            loader = std::make_unique<DataLoader>(data_config);
            if (validate_every > 0) {
                DataLoaderConfig val_config = data_config;
                val_config.split = DatasetSplit::Validation;
                val_loader = std::make_unique<DataLoader>(val_config);
            }
        }

        if (vocab_override > 0) {
            model_config.vocab_size = vocab_override;
        } else if (model_config.vocab_size <= 0 && loader) {
            model_config.vocab_size = loader->vocab_size();
        }

        if (model_config.vocab_size <= 0) {
            throw std::invalid_argument("vocab_size must be provided by dataset metadata, --vocab-size, or a checkpoint.");
        }
        if (loader && model_config.vocab_size <= loader->max_token_id()) {
            throw std::invalid_argument("Configured vocabulary size is smaller than the largest token id in the dataset.");
        }

        std::string architecture_reason;
        if (!architecture_supported_by_current_transformer(model_config.architecture, architecture_reason)) {
            throw std::runtime_error(
                "Requested architecture is not implemented by the current runtime: " + architecture_reason +
                ". Selected config: " + architecture_summary(model_config.architecture)
            );
        }

        if (loader) {
            std::cout << "Dataset tokens: " << loader->token_count() << "\n";
        }
        std::cout << "Dataset format: " << dataset_format_name(data_config.format) << "\n";
        if (loader) {
            std::cout << "Dataset storage: " << loader->storage_backend_name() << "\n";
            std::cout << "Dataset prefetch: " << data_config.prefetch_batches << " batches\n";
        }
        std::cout << "Vocabulary size: " << model_config.vocab_size << "\n";
        std::cout << "Sequence length: " << model_config.seq_len
                  << ", batch size: " << model_config.batch_size << "\n";
        std::cout << "Architecture: " << architecture_summary(model_config.architecture) << "\n";
        std::cout << "Optimizer: AdamW"
                  << " lr=" << model_config.learning_rate
                  << " schedule=" << learning_rate_schedule_name(model_config.lr_schedule)
                  << " beta1=" << model_config.adam_beta1
                  << " beta2=" << model_config.adam_beta2
                  << " eps=" << model_config.adam_epsilon
                  << " wd=" << model_config.weight_decay
                  << " clip=" << model_config.max_grad_norm
                  << " grad_accum=" << model_config.gradient_accumulation_steps << "\n";
        std::cout << "Optimizer backend: " << (model_config.cuda_optimizer ? "CUDA" : "CPU") << "\n";
        if (model_config.cuda_output_head) {
            std::cout << "Output head backend: CUDA/" << cpt::linalg::gemm_backend_name() << "\n";
        } else {
            std::cout << "Output head backend: CPU\n";
        }
        std::cout << "FFN backend: "
                  << (model_config.cuda_ffn ? std::string("CUDA/") + cpt::linalg::gemm_backend_name() : "CPU")
                  << "\n";
        std::cout << "Attention output backend: "
                  << (model_config.cuda_attention_output ? std::string("CUDA/") + cpt::linalg::gemm_backend_name() : "CPU")
                  << "\n";
        std::cout << "QKV projection backend: "
                  << (model_config.cuda_qkv ? std::string("CUDA/") + cpt::linalg::gemm_backend_name() : "CPU")
                  << "\n";
        std::cout << "Attention core backend: " << (model_config.cuda_attention_core ? "CUDA" : "CPU") << "\n";
        std::cout << "LayerNorm backend: " << (model_config.cuda_layernorm ? "CUDA" : "CPU") << "\n";
        std::cout << "Embedding backend: " << (model_config.cuda_embeddings ? "CUDA" : "CPU") << "\n";
        std::cout << "Precision policy: " << precision_policy_name(model_config.precision_policy) << "\n";
        std::cout << "Linalg execution plan: " << cpt::linalg::execution_plan_summary(linalg_plan) << "\n";
        for (const cpt::linalg::WorkerDescriptor& worker : linalg_plan.workers) {
            std::cout << "  worker " << worker.id
                      << ": " << cpt::linalg::worker_kind_name(worker.kind)
                      << " role=" << cpt::linalg::worker_role_name(worker.role);
            if (worker.device_id >= 0) {
                std::cout << " device=" << worker.device_id;
            }
            if (worker.kind == cpt::linalg::WorkerKind::DataParallelRank) {
                std::cout << " rank=" << worker.rank;
            }
            if (!worker.name.empty()) {
                std::cout << " name=" << worker.name;
            }
            std::cout << "\n";
        }
        std::cout << "Linalg plugins:";
        for (const cpt::linalg::PluginDescriptor& plugin : linalg_plan.plugins) {
            if (plugin.available) {
                std::cout << " " << plugin.name << "(" << plugin.category << ")";
            }
        }
        std::cout << "\n";
        std::cout << "Linalg workspaces: " << linalg_runtime->workspace_count() << "\n";
        for (const cpt::linalg::WorkerDescriptor& worker : linalg_runtime->plan().workers) {
            if (worker.kind != cpt::linalg::WorkerKind::CudaDevice) {
                continue;
            }
            const cpt::linalg::WorkspaceArena& arena = linalg_runtime->workspace_for_device(worker.device_id);
            std::cout << "  workspace device=" << arena.device_id()
                      << " reserved=" << arena.reserved_bytes()
                      << " used=" << arena.used_bytes() << "\n";
        }
        std::cout << "Linalg streams: " << linalg_runtime->stream_count() << "\n";
        for (const cpt::linalg::WorkerDescriptor& worker : linalg_runtime->plan().workers) {
            if (worker.kind != cpt::linalg::WorkerKind::CudaDevice) {
                continue;
            }
            const cpt::linalg::Stream& stream = linalg_runtime->stream_for_device(worker.device_id);
            std::cout << "  stream device=" << stream.device_id
                      << " handle=" << (stream.handle != nullptr ? "ready" : "null") << "\n";
        }
        std::cout << "Tensor parallel size: " << model_config.tensor_parallel_size << "\n";
        std::cout << "Data parallel: rank " << model_config.data_parallel_rank
                  << "/" << model_config.data_parallel_size << "\n";
        std::cout << "Collective backend: " << model_config.collective_backend << "\n";
        if (model_config.data_parallel_size > 1) {
            std::cout << "Distributed sync dir: " << model_config.distributed_sync_dir << "\n";
        }
        if (!model_config.device_ids.empty()) {
            std::cout << "CUDA device ids:";
            for (int id : model_config.device_ids) {
                std::cout << " " << id;
            }
            std::cout << "\n";
        }
        if (model_config.lr_schedule == LearningRateSchedule::WarmupCosine) {
            std::cout << "LR schedule params:"
                      << " warmup=" << model_config.warmup_steps
                      << " decay=" << model_config.lr_decay_steps
                      << " min_lr=" << model_config.min_learning_rate << "\n";
        }
        if (arch_overridden) {
            std::cout << "Architecture overrides were provided on the command line.\n";
        }

        std::cout << "Initializing transformer...\n";
        Transformer model(model_config, linalg_runtime.get());
        if (!checkpoint_in.empty()) {
            model.load_checkpoint(checkpoint_in);
            std::cout << "Loaded checkpoint from " << checkpoint_in << " at step " << model.step() << "\n";
        } else {
            model.init_parameters();
        }

        float best_val_loss = std::numeric_limits<float>::infinity();
        while (model.step() < steps) {
            if (!loader) {
                throw std::runtime_error("Training steps require a dataset.");
            }
            auto batch = loader->next_batch();
            const auto step_start = std::chrono::steady_clock::now();
            const float loss = model.train_step(batch.input_ids, batch.target_ids);
            const auto step_end = std::chrono::steady_clock::now();
            const double step_ms = std::chrono::duration<double, std::milli>(step_end - step_start).count();
            const double tokens_per_second =
                step_ms > 0.0 ? (static_cast<double>(model_config.batch_size) * model_config.seq_len * 1000.0) / step_ms : 0.0;
            if (model.just_applied_update()) {
                std::cout << "Step " << model.step()
                          << "  lr=" << model.current_learning_rate()
                          << "  loss=" << loss
                          << "  ms=" << step_ms
                          << "  tok/s=" << tokens_per_second << "\n";
            } else {
                std::cout << "Accumulating update " << (model.step() + 1)
                          << "  micro=" << model.accumulation_step() << "/" << model.gradient_accumulation_steps()
                          << "  loss=" << loss
                          << "  ms=" << step_ms
                          << "  tok/s=" << tokens_per_second << "\n";
            }
            if (model.just_applied_update() && validate_every > 0 && val_loader && (model.step() % validate_every) == 0) {
                float total_val_loss = 0.0f;
                for (int i = 0; i < val_steps; ++i) {
                    auto val_batch = val_loader->next_batch();
                    total_val_loss += model.eval_loss(val_batch.input_ids, val_batch.target_ids);
                }
                const float average_val_loss = total_val_loss / static_cast<float>(val_steps);
                std::cout << "Validation step " << model.step() << "  loss=" << average_val_loss << "\n";
                if (!best_checkpoint_out.empty() && average_val_loss < best_val_loss) {
                    best_val_loss = average_val_loss;
                    model.save_checkpoint(best_checkpoint_out);
                    std::cout << "Best checkpoint saved to " << best_checkpoint_out
                              << "  val_loss=" << average_val_loss << "\n";
                }
            }
            if (model.just_applied_update() && checkpoint_every > 0 && !checkpoint_out.empty() && (model.step() % checkpoint_every) == 0) {
                model.save_checkpoint(checkpoint_out);
                std::cout << "Checkpoint saved to " << checkpoint_out << "\n";
            }
        }

        if (!checkpoint_out.empty()) {
            model.save_checkpoint(checkpoint_out);
            std::cout << "Final checkpoint saved to " << checkpoint_out << "\n";
        }

        if (generate) {
            std::vector<int> prompt_tokens = !prompt_ids_raw.empty() ? parse_prompt_ids(prompt_ids_raw) : bytes_from_prompt(prompt);
            std::vector<int> generated_tokens = generate_tokens(
                model,
                model_config,
                prompt_tokens,
                max_new_tokens,
                temperature,
                top_k,
                sample_seed);
            print_generated_tokens(generated_tokens, data_config.format);
        }

        std::cout << "Done.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
