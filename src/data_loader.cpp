#include "data_loader.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

class DataLoader::MappedFile {
public:
    explicit MappedFile(const std::string& path) {
#ifdef _WIN32
        file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to open dataset file: " + path);
        }

        LARGE_INTEGER size;
        if (!GetFileSizeEx(file_, &size) || size.QuadPart < 0) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("Failed to determine dataset size: " + path);
        }
        size_ = static_cast<std::size_t>(size.QuadPart);
        if (size_ == 0) {
            return;
        }

        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_ == nullptr) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("Failed to create dataset mapping: " + path);
        }

        data_ = static_cast<const unsigned char*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (data_ == nullptr) {
            CloseHandle(mapping_);
            CloseHandle(file_);
            mapping_ = nullptr;
            file_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("Failed to map dataset file: " + path);
        }
#else
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open dataset file: " + path);
        }

        struct stat st;
        if (fstat(fd_, &st) != 0 || st.st_size < 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to determine dataset size: " + path);
        }
        size_ = static_cast<std::size_t>(st.st_size);
        if (size_ == 0) {
            return;
        }

        void* mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to map dataset file: " + path);
        }
        data_ = static_cast<const unsigned char*>(mapped);
#endif
    }

    ~MappedFile() {
#ifdef _WIN32
        if (data_ != nullptr) {
            UnmapViewOfFile(data_);
        }
        if (mapping_ != nullptr) {
            CloseHandle(mapping_);
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
        }
#else
        if (data_ != nullptr) {
            munmap(const_cast<unsigned char*>(data_), size_);
        }
        if (fd_ >= 0) {
            close(fd_);
        }
#endif
    }

    const unsigned char* data() const {
        return data_;
    }

    std::size_t size() const {
        return size_;
    }

private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
    const unsigned char* data_ = nullptr;
    std::size_t size_ = 0;
};

struct DataLoader::BinaryShardView {
    const unsigned char* data = nullptr;
    std::size_t token_begin = 0;
    std::size_t token_count = 0;
};

struct DataLoader::BinaryShardDescriptor {
    std::string path;
    std::size_t token_count = 0;
};

namespace {

namespace fs = std::filesystem;

std::string read_text_file(const fs::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open dataset manifest: " + path.string());
    }

    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

std::string extract_string_value(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return {};
    }
    return match[1].str();
}

std::size_t extract_size_value(const std::string& content, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*([0-9]+)");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return 0;
    }
    return static_cast<std::size_t>(std::stoull(match[1].str()));
}

int extract_int_value(const std::string& content, const std::string& key, int default_value = 0) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
    std::smatch match;
    if (!std::regex_search(content, match, pattern)) {
        return default_value;
    }
    return std::stoi(match[1].str());
}

template <typename T>
T read_scalar_token(const unsigned char* data, std::size_t index) {
    T value{};
    std::memcpy(&value, data + index * sizeof(T), sizeof(T));
    return value;
}

template <typename T>
int read_mapped_token_as_int(const unsigned char* data, std::size_t index) {
    const T value = read_scalar_token<T>(data, index);
    if constexpr (std::is_same_v<T, std::uint32_t>) {
        if (value > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Token id exceeds supported int range.");
        }
    }
    return static_cast<int>(value);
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

} // namespace

DataLoader::DataLoader(const DataLoaderConfig& config)
    : config_(config), rng_(config.seed) {
    if (config_.dataset_path.empty()) {
        throw std::invalid_argument("A dataset path is required.");
    }
    if (config_.seq_len <= 0) {
        throw std::invalid_argument("Sequence length must be positive.");
    }
    if (config_.batch_size <= 0) {
        throw std::invalid_argument("Batch size must be positive.");
    }
    if (config_.train_fraction <= 0.0f || config_.train_fraction >= 1.0f) {
        throw std::invalid_argument("train_fraction must be between 0 and 1.");
    }
    if (config_.prefetch_batches < 0) {
        throw std::invalid_argument("prefetch_batches cannot be negative.");
    }

    load_dataset();
    configure_split();
    start_prefetch();
}

DataLoader::~DataLoader() {
    stop_prefetch();
}

DataBatch DataLoader::next_batch() {
    if (config_.prefetch_batches <= 0) {
        return build_batch();
    }

    std::unique_lock<std::mutex> lock(prefetch_mutex_);
    prefetch_cv_.wait(lock, [&]() {
        return stop_prefetch_ || prefetch_exception_ || !prefetch_queue_.empty();
    });

    if (prefetch_exception_) {
        std::rethrow_exception(prefetch_exception_);
    }
    if (prefetch_queue_.empty()) {
        throw std::runtime_error("Data prefetch stopped before a batch was available.");
    }

    DataBatch batch = std::move(prefetch_queue_.front());
    prefetch_queue_.pop_front();
    lock.unlock();
    prefetch_cv_.notify_all();
    return batch;
}

DataBatch DataLoader::build_batch() {
    const std::size_t window = static_cast<std::size_t>(config_.seq_len) + 1;
    const std::size_t available = split_end_ - split_begin_;
    if (available < window) {
        throw std::runtime_error("Dataset split is too small for the configured sequence length.");
    }

    DataBatch batch;
    batch.input_ids.resize(static_cast<std::size_t>(config_.batch_size) * config_.seq_len);
    batch.target_ids.resize(static_cast<std::size_t>(config_.batch_size) * config_.seq_len);

    const std::size_t max_start = split_end_ - window;
    std::uniform_int_distribution<std::size_t> dist(split_begin_, max_start);

    for (int batch_index = 0; batch_index < config_.batch_size; ++batch_index) {
        const std::size_t start = dist(rng_);
        const std::size_t output_offset = static_cast<std::size_t>(batch_index) * config_.seq_len;
        for (int pos = 0; pos < config_.seq_len; ++pos) {
            batch.input_ids[output_offset + pos] = read_token(start + pos);
            batch.target_ids[output_offset + pos] = read_token(start + pos + 1);
        }
    }

    return batch;
}

void DataLoader::start_prefetch() {
    if (config_.prefetch_batches <= 0) {
        return;
    }

    stop_prefetch_ = false;
    prefetch_thread_ = std::thread(&DataLoader::prefetch_loop, this);
}

void DataLoader::stop_prefetch() {
    {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        stop_prefetch_ = true;
    }
    prefetch_cv_.notify_all();
    if (prefetch_thread_.joinable()) {
        prefetch_thread_.join();
    }
}

void DataLoader::prefetch_loop() {
    try {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(prefetch_mutex_);
                prefetch_cv_.wait(lock, [&]() {
                    return stop_prefetch_ ||
                           prefetch_queue_.size() < static_cast<std::size_t>(config_.prefetch_batches);
                });
                if (stop_prefetch_) {
                    return;
                }
            }

            DataBatch batch = build_batch();

            {
                std::lock_guard<std::mutex> lock(prefetch_mutex_);
                if (stop_prefetch_) {
                    return;
                }
                prefetch_queue_.push_back(std::move(batch));
            }
            prefetch_cv_.notify_all();
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(prefetch_mutex_);
            prefetch_exception_ = std::current_exception();
        }
        prefetch_cv_.notify_all();
    }
}

std::size_t DataLoader::token_count() const {
    return token_count_;
}

int DataLoader::vocab_size() const {
    return vocab_size_;
}

int DataLoader::max_token_id() const {
    return max_token_id_;
}

const std::string& DataLoader::storage_backend_name() const {
    return storage_backend_;
}

void DataLoader::load_dataset() {
    switch (config_.format) {
    case DatasetFormat::Bytes:
        load_bytes_dataset();
        break;
    case DatasetFormat::UInt16:
        load_uint16_dataset();
        break;
    case DatasetFormat::UInt32:
        load_uint32_dataset();
        break;
    case DatasetFormat::TextTokenIds:
        load_text_token_ids_dataset();
        break;
    }

    if (token_count_ < 2) {
        throw std::runtime_error("Dataset must contain at least two tokens.");
    }
}

void DataLoader::configure_split() {
    const std::size_t total_tokens = token_count_;
    const std::size_t split_point = static_cast<std::size_t>(static_cast<double>(total_tokens) * config_.train_fraction);
    const std::size_t min_required = static_cast<std::size_t>(config_.seq_len) + 1;

    if (config_.split == DatasetSplit::Train) {
        split_begin_ = 0;
        split_end_ = split_point;
    } else {
        split_begin_ = split_point;
        split_end_ = total_tokens;
    }

    if (split_end_ <= split_begin_ || (split_end_ - split_begin_) < min_required) {
        throw std::runtime_error("Dataset split does not contain enough tokens for one training window.");
    }
}

void DataLoader::load_bytes_dataset() {
    load_fixed_width_dataset(sizeof(std::uint8_t), 256);
    max_token_id_ = 255;
}

void DataLoader::load_uint16_dataset() {
    load_fixed_width_dataset(sizeof(std::uint16_t));
}

void DataLoader::load_uint32_dataset() {
    load_fixed_width_dataset(sizeof(std::uint32_t));
}

void DataLoader::load_text_token_ids_dataset() {
    std::ifstream input(config_.dataset_path);
    if (!input) {
        throw std::runtime_error("Failed to open dataset file: " + config_.dataset_path);
    }

    std::int64_t token = 0;
    int max_value = 0;
    while (input >> token) {
        if (token < 0 || token > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Token id is out of supported range in dataset: " + config_.dataset_path);
        }
        tokens_.push_back(static_cast<int>(token));
        max_value = std::max(max_value, static_cast<int>(token));
    }

    if (!input.eof()) {
        throw std::runtime_error("Failed while parsing token id dataset: " + config_.dataset_path);
    }

    token_count_ = tokens_.size();
    max_token_id_ = max_value;
    vocab_size_ = max_token_id_ + 1;
    storage_backend_ = "in_memory";
}

void DataLoader::load_fixed_width_dataset(std::size_t token_width, int fixed_vocab_size) {
    mapped_files_.clear();
    mapped_shards_.clear();
    mapped_token_width_ = token_width;
    token_count_ = 0;
    if (fixed_vocab_size > 0) {
        vocab_size_ = fixed_vocab_size;
        max_token_id_ = fixed_vocab_size - 1;
    } else {
        vocab_size_ = 0;
        max_token_id_ = -1;
    }

    const std::vector<BinaryShardDescriptor> shards = load_binary_shard_descriptors();
    open_binary_shards(shards, token_width);

    if (fixed_vocab_size <= 0 && (vocab_size_ <= 0 || max_token_id_ < 0)) {
        derive_token_range_from_mapped_data();
    }

    storage_backend_ = mapped_shards_.size() > 1 ? "mmap_sharded" : "mmap";
}

std::vector<DataLoader::BinaryShardDescriptor> DataLoader::load_binary_shard_descriptors() {
    const fs::path dataset_path(config_.dataset_path);
    if (dataset_path.extension() != ".json") {
        return { BinaryShardDescriptor{ dataset_path.lexically_normal().string(), 0 } };
    }

    const std::string content = read_text_file(dataset_path);
    const bool has_shards_array = std::regex_search(content, std::regex(R"("shards"\s*:\s*\[)"));
    if (extract_string_value(content, "dataset_kind") != "sharded" && !has_shards_array) {
        return { BinaryShardDescriptor{ dataset_path.lexically_normal().string(), 0 } };
    }

    const std::string manifest_format = extract_string_value(content, "format");
    if (!manifest_format.empty() && manifest_format != dataset_format_name(config_.format)) {
        throw std::runtime_error(
            "Shard manifest format '" + manifest_format +
            "' does not match the requested loader format '" + dataset_format_name(config_.format) + "'.");
    }

    const int manifest_vocab_size = extract_int_value(content, "vocab_size", 0);
    const int manifest_max_token_id = extract_int_value(content, "max_token_id", -1);
    const std::size_t manifest_num_tokens = extract_size_value(content, "num_tokens");
    if (manifest_vocab_size > 0) {
        vocab_size_ = manifest_vocab_size;
    }
    if (manifest_max_token_id >= 0) {
        max_token_id_ = manifest_max_token_id;
    } else if (manifest_vocab_size > 0) {
        max_token_id_ = manifest_vocab_size - 1;
    }
    if (manifest_num_tokens > 0) {
        token_count_ = manifest_num_tokens;
    }

    const std::regex shard_pattern(
        R"shard(\{\s*"path"\s*:\s*"([^"]+)"\s*,\s*"num_tokens"\s*:\s*([0-9]+)\s*\})shard");
    std::vector<BinaryShardDescriptor> shards;
    for (std::sregex_iterator it(content.begin(), content.end(), shard_pattern), end; it != end; ++it) {
        fs::path shard_path((*it)[1].str());
        if (!shard_path.is_absolute()) {
            shard_path = dataset_path.parent_path() / shard_path;
        }
        shards.push_back(BinaryShardDescriptor{
            shard_path.lexically_normal().string(),
            static_cast<std::size_t>(std::stoull((*it)[2].str()))
        });
    }
    if (shards.empty()) {
        throw std::runtime_error("Shard manifest does not contain any shard entries: " + dataset_path.string());
    }
    return shards;
}

void DataLoader::open_binary_shards(const std::vector<BinaryShardDescriptor>& shards, std::size_t token_width) {
    mapped_files_.reserve(shards.size());
    mapped_shards_.reserve(shards.size());

    std::size_t current_token_begin = 0;
    std::size_t derived_total_tokens = 0;
    for (const BinaryShardDescriptor& descriptor : shards) {
        auto mapped_file = std::make_unique<MappedFile>(descriptor.path);
        if ((mapped_file->size() % token_width) != 0) {
            throw std::runtime_error("Dataset byte size is not aligned to token width: " + descriptor.path);
        }

        const std::size_t actual_token_count = mapped_file->size() / token_width;
        if (descriptor.token_count > 0 && descriptor.token_count != actual_token_count) {
            throw std::runtime_error("Shard token count does not match manifest for: " + descriptor.path);
        }

        mapped_shards_.push_back(BinaryShardView{
            mapped_file->data(),
            current_token_begin,
            actual_token_count
        });
        current_token_begin += actual_token_count;
        derived_total_tokens += actual_token_count;
        mapped_files_.push_back(std::move(mapped_file));
    }

    if (token_count_ > 0 && token_count_ != derived_total_tokens) {
        throw std::runtime_error("Manifest total token count does not match shard contents.");
    }
    token_count_ = derived_total_tokens;
}

void DataLoader::derive_token_range_from_mapped_data() {
    int max_value = -1;
    for (const BinaryShardView& shard : mapped_shards_) {
        for (std::size_t i = 0; i < shard.token_count; ++i) {
            max_value = std::max(max_value, [&]() {
                switch (config_.format) {
                case DatasetFormat::Bytes:
                    return static_cast<int>(shard.data[i]);
                case DatasetFormat::UInt16:
                    return read_mapped_token_as_int<std::uint16_t>(shard.data, i);
                case DatasetFormat::UInt32:
                    return read_mapped_token_as_int<std::uint32_t>(shard.data, i);
                case DatasetFormat::TextTokenIds:
                    break;
                }
                throw std::runtime_error("Unsupported mapped dataset format.");
            }());
        }
    }

    max_token_id_ = max_value;
    vocab_size_ = max_token_id_ + 1;
}

int DataLoader::read_token(std::size_t index) const {
    if (index >= token_count_) {
        throw std::out_of_range("Token index out of range.");
    }

    if (!tokens_.empty()) {
        return tokens_[index];
    }

    const auto shard_it = std::upper_bound(
        mapped_shards_.begin(),
        mapped_shards_.end(),
        index,
        [](std::size_t value, const BinaryShardView& shard) {
            return value < shard.token_begin;
        });

    if (shard_it == mapped_shards_.begin()) {
        throw std::runtime_error("Failed to resolve mapped shard for token index.");
    }

    const BinaryShardView& shard = *(shard_it - 1);
    const std::size_t local_index = index - shard.token_begin;
    if (local_index >= shard.token_count) {
        throw std::runtime_error("Failed to resolve mapped shard for token index.");
    }

    switch (config_.format) {
    case DatasetFormat::Bytes:
        return static_cast<int>(shard.data[local_index]);
    case DatasetFormat::UInt16:
        return read_mapped_token_as_int<std::uint16_t>(shard.data, local_index);
    case DatasetFormat::UInt32:
        return read_mapped_token_as_int<std::uint32_t>(shard.data, local_index);
    case DatasetFormat::TextTokenIds:
        break;
    }

    throw std::runtime_error("Unsupported dataset format.");
}
