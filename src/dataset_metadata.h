#ifndef CPT_LLM_DATASET_METADATA_H
#define CPT_LLM_DATASET_METADATA_H

#include "data_loader.h"

#include <string>

struct DatasetMetadata {
    bool found = false;
    std::string metadata_path;
    std::string dataset_path;
    std::string tokenizer;
    std::string dtype;
    DatasetFormat format = DatasetFormat::Bytes;
    int vocab_size = 0;
    std::size_t num_tokens = 0;
};

DatasetMetadata load_dataset_metadata_for_path(const std::string& dataset_or_metadata_path);

#endif // CPT_LLM_DATASET_METADATA_H
