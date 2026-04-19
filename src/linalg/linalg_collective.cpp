#include "linalg/linalg.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace cpt::linalg {
namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kGradientSyncMagic = 0x52475044u;
constexpr std::uint32_t kGradientSyncVersion = 1u;

template <typename T>
void write_binary(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void read_binary(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
}

void require_stream_ok(const std::ios& stream, const std::string& path) {
    if (!stream) {
        throw std::runtime_error("Collective I/O failed: " + path);
    }
}

void require_finite_vector(const std::vector<float>& values, const std::string& name) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("Non-finite value encountered in " + name + " at index " + std::to_string(i));
        }
    }
}

std::uint64_t total_size(const std::vector<std::uint64_t>& tensor_sizes) {
    std::uint64_t total = 0;
    for (std::uint64_t size : tensor_sizes) {
        total += size;
    }
    return total;
}

fs::path step_dir(const DistributedContext& context, std::int64_t step) {
    return fs::path(context.sync_dir) / ("step_" + std::to_string(step));
}

fs::path rank_file(const DistributedContext& context, std::int64_t step, int rank) {
    return step_dir(context, step) / ("rank_" + std::to_string(rank) + ".grad");
}

void validate_context(const DistributedContext& context) {
    if (context.world_size <= 0) {
        throw std::runtime_error("Distributed collective world_size must be positive.");
    }
    if (context.rank < 0 || context.rank >= context.world_size) {
        throw std::runtime_error("Distributed collective rank must be in [0, world_size).");
    }
    if (context.timeout_ms <= 0) {
        throw std::runtime_error("Distributed collective timeout_ms must be positive.");
    }
    if (context.world_size > 1 && context.sync_dir.empty()) {
        throw std::runtime_error("Distributed collective sync_dir is required when world_size > 1.");
    }
}

void write_rank_file(
    const fs::path& path,
    const DistributedContext& context,
    std::int64_t step,
    const std::vector<std::uint64_t>& tensor_sizes,
    const std::vector<float>& local_values) {
    fs::create_directories(path.parent_path());
    const fs::path temp_path = path.string() + ".tmp." + std::to_string(context.rank);
    fs::remove(temp_path);
    fs::remove(path);

    {
        std::ofstream out(temp_path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open collective file for writing: " + temp_path.string());
        }

        write_binary(out, kGradientSyncMagic);
        write_binary(out, kGradientSyncVersion);
        write_binary(out, static_cast<int32_t>(context.world_size));
        write_binary(out, static_cast<int32_t>(context.rank));
        write_binary(out, step);
        write_binary(out, static_cast<std::uint64_t>(tensor_sizes.size()));
        write_binary(out, static_cast<std::uint64_t>(local_values.size()));
        for (std::uint64_t size : tensor_sizes) {
            write_binary(out, size);
        }
        if (!local_values.empty()) {
            out.write(
                reinterpret_cast<const char*>(local_values.data()),
                static_cast<std::streamsize>(local_values.size() * sizeof(float)));
        }
        require_stream_ok(out, temp_path.string());
    }

    fs::rename(temp_path, path);
}

std::vector<float> read_rank_file(
    const fs::path& path,
    const DistributedContext& context,
    std::int64_t step,
    int expected_rank,
    const std::vector<std::uint64_t>& expected_tensor_sizes,
    std::uint64_t expected_total_size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open collective file for reading: " + path.string());
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    int32_t world_size = 0;
    int32_t rank = 0;
    std::int64_t file_step = 0;
    std::uint64_t vector_count = 0;
    std::uint64_t flat_count = 0;
    read_binary(in, magic);
    read_binary(in, version);
    read_binary(in, world_size);
    read_binary(in, rank);
    read_binary(in, file_step);
    read_binary(in, vector_count);
    read_binary(in, flat_count);

    if (magic != kGradientSyncMagic || version != kGradientSyncVersion) {
        throw std::runtime_error("Unsupported collective file format: " + path.string());
    }
    if (world_size != context.world_size || rank != expected_rank || file_step != step) {
        throw std::runtime_error("Collective file belongs to a different distributed step: " + path.string());
    }
    if (vector_count != expected_tensor_sizes.size() || flat_count != expected_total_size) {
        throw std::runtime_error("Collective file has incompatible gradient shape: " + path.string());
    }

    for (std::uint64_t expected_size : expected_tensor_sizes) {
        std::uint64_t actual_size = 0;
        read_binary(in, actual_size);
        if (actual_size != expected_size) {
            throw std::runtime_error("Collective file has incompatible tensor size: " + path.string());
        }
    }

    std::vector<float> values(static_cast<size_t>(flat_count), 0.0f);
    if (!values.empty()) {
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
    require_stream_ok(in, path.string());
    require_finite_vector(values, "collective_peer_values");
    return values;
}

void all_reduce_average_filesystem(
    const DistributedContext& context,
    std::int64_t step,
    const std::vector<std::uint64_t>& tensor_sizes,
    const std::vector<float>& local_values,
    std::vector<float>& averaged_values) {
    const std::uint64_t expected_total_size = total_size(tensor_sizes);
    if (expected_total_size != local_values.size()) {
        throw std::runtime_error("Collective local buffer does not match tensor size metadata.");
    }

    const fs::path local_path = rank_file(context, step, context.rank);
    write_rank_file(local_path, context, step, tensor_sizes, local_values);

    const fs::path current_step_dir = step_dir(context, step);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(context.timeout_ms);
    while (true) {
        bool all_present = true;
        for (int rank = 0; rank < context.world_size; ++rank) {
            if (!fs::exists(rank_file(context, step, rank))) {
                all_present = false;
                break;
            }
        }
        if (all_present) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("Timed out waiting for distributed collective peers in " + current_step_dir.string());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    averaged_values.assign(static_cast<size_t>(expected_total_size), 0.0f);
    for (int rank = 0; rank < context.world_size; ++rank) {
        const fs::path peer_path = rank_file(context, step, rank);
        std::vector<float> peer_values =
            read_rank_file(peer_path, context, step, rank, tensor_sizes, expected_total_size);
        for (size_t idx = 0; idx < averaged_values.size(); ++idx) {
            averaged_values[idx] += peer_values[idx];
        }
    }

    const float scale = 1.0f / static_cast<float>(context.world_size);
    for (float& value : averaged_values) {
        value *= scale;
    }
}

} // namespace

CollectiveBackend parse_collective_backend(const std::string& value) {
    if (value == "filesystem" || value == "fs") {
        return CollectiveBackend::Filesystem;
    }
    throw std::invalid_argument("Unsupported collective backend: " + value);
}

const char* collective_backend_name(CollectiveBackend backend) {
    switch (backend) {
    case CollectiveBackend::Filesystem:
        return "filesystem";
    }
    return "unknown";
}

void all_reduce_average(
    const DistributedContext& context,
    std::int64_t step,
    const std::vector<std::uint64_t>& tensor_sizes,
    const std::vector<float>& local_values,
    std::vector<float>& averaged_values) {
    validate_context(context);
    if (context.world_size == 1) {
        averaged_values = local_values;
        return;
    }

    switch (context.collective_backend) {
    case CollectiveBackend::Filesystem:
        all_reduce_average_filesystem(context, step, tensor_sizes, local_values, averaged_values);
        return;
    }

    throw std::runtime_error("Unsupported collective backend.");
}

} // namespace cpt::linalg
