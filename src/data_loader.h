#ifndef CPT_LLM_DATA_LOADER_H
#define CPT_LLM_DATA_LOADER_H

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct DataBatch {
    std::vector<int> input_ids;
    std::vector<int> target_ids;
};

enum class DatasetFormat {
    Bytes,
    UInt16,
    UInt32,
    TextTokenIds
};

enum class DatasetSplit {
    Train,
    Validation
};

struct DataLoaderConfig {
    std::string dataset_path;
    DatasetFormat format = DatasetFormat::Bytes;
    DatasetSplit split = DatasetSplit::Train;
    int seq_len = 0;
    int batch_size = 0;
    float train_fraction = 0.95f;
    std::uint32_t seed = 1234;
    int prefetch_batches = 0;
};

class DataLoader {
public:
    explicit DataLoader(const DataLoaderConfig& config);
    ~DataLoader();
    DataLoader(const DataLoader&) = delete;
    DataLoader& operator=(const DataLoader&) = delete;
    DataBatch next_batch();
    std::size_t token_count() const;
    int vocab_size() const;
    int max_token_id() const;
    const std::string& storage_backend_name() const;

private:
    class MappedFile;
    struct BinaryShardView;
    struct BinaryShardDescriptor;

    DataLoaderConfig config_;
    std::vector<int> tokens_;
    std::vector<std::unique_ptr<MappedFile>> mapped_files_;
    std::vector<BinaryShardView> mapped_shards_;
    std::size_t mapped_token_width_ = 0;
    std::size_t token_count_ = 0;
    std::size_t split_begin_ = 0;
    std::size_t split_end_ = 0;
    int vocab_size_ = 0;
    int max_token_id_ = -1;
    std::string storage_backend_ = "in_memory";
    std::mt19937 rng_;
    std::deque<DataBatch> prefetch_queue_;
    std::mutex prefetch_mutex_;
    std::condition_variable prefetch_cv_;
    std::thread prefetch_thread_;
    std::exception_ptr prefetch_exception_;
    bool stop_prefetch_ = false;

    void load_dataset();
    void configure_split();
    void load_bytes_dataset();
    void load_uint16_dataset();
    void load_uint32_dataset();
    void load_text_token_ids_dataset();
    void load_fixed_width_dataset(std::size_t token_width, int fixed_vocab_size = 0);
    std::vector<BinaryShardDescriptor> load_binary_shard_descriptors();
    void open_binary_shards(const std::vector<BinaryShardDescriptor>& shards, std::size_t token_width);
    void derive_token_range_from_mapped_data();
    DataBatch build_batch();
    void start_prefetch();
    void stop_prefetch();
    void prefetch_loop();
    int read_token(std::size_t index) const;
};

#endif // CPT_LLM_DATA_LOADER_H
