#include "dataset_metadata.h"

#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open metadata file: " + path.string());
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::string extract_string_value(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return {};
    }
    return match[1].str();
}

bool has_key(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:");
    return std::regex_search(content, pattern);
}

int extract_int_value(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return 0;
    }
    return std::stoi(match[1].str());
}

std::size_t extract_size_value(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*([0-9]+)");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return 0;
    }
    return static_cast<std::size_t>(std::stoull(match[1].str()));
}

DatasetFormat infer_format_from_metadata(const std::string& mode, const std::string& dtype) {
    if (dtype == "bytes") {
        return DatasetFormat::Bytes;
    }
    if (mode == "bytes") {
        return DatasetFormat::Bytes;
    }
    if (dtype == "u16") {
        return DatasetFormat::UInt16;
    }
    if (dtype == "u32") {
        return DatasetFormat::UInt32;
    }
    if (dtype == "text_ids") {
        return DatasetFormat::TextTokenIds;
    }
    throw std::runtime_error("Could not infer trainer dataset format from metadata.");
}

DatasetMetadata load_metadata_file(const fs::path& metadata_path) {
    const std::string content = read_file(metadata_path);

    DatasetMetadata metadata;
    metadata.found = true;
    metadata.metadata_path = metadata_path.string();
    metadata.dataset_path = extract_string_value(content, "output");
    metadata.tokenizer = extract_string_value(content, "tokenizer");
    metadata.dtype = extract_string_value(content, "dtype");
    const std::string trainer_format = extract_string_value(content, "trainer_format");
    const std::string dataset_kind = extract_string_value(content, "dataset_kind");
    metadata.vocab_size = extract_int_value(content, "vocab_size");
    metadata.num_tokens = extract_size_value(content, "num_tokens");

    const std::string mode = extract_string_value(content, "mode");
    const bool is_sharded_manifest = dataset_kind == "sharded";
    if (metadata.dataset_path.empty() && !is_sharded_manifest) {
        throw std::runtime_error("Dataset metadata is missing the 'output' field: " + metadata_path.string());
    }
    if (metadata.dtype.empty() && mode != "bytes") {
        throw std::runtime_error("Dataset metadata is missing the 'dtype' field: " + metadata_path.string());
    }

    if (!trainer_format.empty() || !metadata.dtype.empty() || mode == "bytes") {
        metadata.format = infer_format_from_metadata(mode, !trainer_format.empty() ? trainer_format : metadata.dtype);
    } else if (has_key(content, "format")) {
        metadata.format = infer_format_from_metadata({}, extract_string_value(content, "format"));
    }

    if (is_sharded_manifest) {
        metadata.dataset_path = metadata_path.lexically_normal().string();
        return metadata;
    }

    const fs::path output_path(metadata.dataset_path);
    fs::path resolved_dataset_path;
    if (output_path.is_absolute()) {
        resolved_dataset_path = output_path;
    } else if (fs::exists(output_path)) {
        resolved_dataset_path = output_path;
    } else {
        resolved_dataset_path = metadata_path.parent_path() / output_path;
    }
    metadata.dataset_path = resolved_dataset_path.lexically_normal().string();
    return metadata;
}

} // namespace

DatasetMetadata load_dataset_metadata_for_path(const std::string& dataset_or_metadata_path) {
    const fs::path input_path(dataset_or_metadata_path);
    fs::path metadata_path = input_path;

    if (metadata_path.extension() != ".json") {
        metadata_path += ".json";
    }

    if (!fs::exists(metadata_path)) {
        return DatasetMetadata{};
    }

    return load_metadata_file(metadata_path);
}
