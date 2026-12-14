#include "csr_class.h"
#include "spatial_virtual_grid.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace spatial_virtual_grid {

template <typename T1>
void validate_bucket_capacity(
    const csr_hash_class& edge_hash,
    const spatial_virtual_grid::vGridConfig<T1>& config,
    std::array<myUint, 3>& threads,
    std::array<myUint, 3>& blocks,
    const unsigned int max_threads_z,
    const unsigned int max_threads_per_block,
    const std::string& message
) {
  
    const auto& h_index = edge_hash.index;
    const size_t nx = config.num_cells_x;
    const size_t ny = config.num_cells_y;
    const size_t total_buckets = nx * ny;

    if (h_index.empty() || total_buckets != h_index.size() - 1) {
        throw std::runtime_error(
            "Virtual Grid Error: bucket count (" + std::to_string(total_buckets) +
            ") does not match CSR index size (" +
            std::to_string(h_index.empty() ? 0 : h_index.size() - 1) + ")."
        );
    }

    size_t max_idx = 0;
    size_t max_elems_in_bucket = 0;
    for (size_t i = 0; i < total_buckets; ++i) {
        const size_t elems_in_bucket = h_index[i + 1] - h_index[i];
        if (elems_in_bucket > max_elems_in_bucket) {
            max_elems_in_bucket = elems_in_bucket;
            max_idx = i;
        }
    }

    if (max_elems_in_bucket == 0) {
        throw std::runtime_error("Virtual Grid Error: no mesh elements registered in any bucket.");
    }

    constexpr unsigned int CUDA_MAX_TPB         = 1024u;
    constexpr unsigned int CUDA_MAX_BLOCK_DIM_Z = 64u;

    const unsigned int safe_max_z = std::max<unsigned int>(1u, max_threads_z);
    const unsigned int safe_max_tpb = std::max<unsigned int>(
        1u,
        static_cast<unsigned int>(std::bit_floor(std::clamp<unsigned int>(max_threads_per_block, 1u, CUDA_MAX_TPB)))
    );
    const unsigned int effective_max_z = std::min<unsigned int>(
        safe_max_z,
        std::min<unsigned int>(CUDA_MAX_BLOCK_DIM_Z, safe_max_tpb)
    );
    const size_t required_z = std::bit_ceil(max_elems_in_bucket);

    if (max_elems_in_bucket > effective_max_z || required_z > CUDA_MAX_BLOCK_DIM_Z || required_z > safe_max_tpb) {
        const double ratio = static_cast<double>(max_elems_in_bucket) / static_cast<double>(effective_max_z);
        const size_t scale = std::max<size_t>(2, static_cast<size_t>(std::ceil(std::sqrt(ratio)) + 0.5));
        throw std::runtime_error(
            "Virtual Grid Error: peak bucket #" + std::to_string(max_idx) + " has " +
            std::to_string(max_elems_in_bucket) + " elements, exceeding Z-thread cap (" +
            std::to_string(effective_max_z) + "). Consider increasing virtual_grid_size to [" +
            std::to_string(nx * scale) + ", " + std::to_string(ny * scale) + "]."
        );
    }

    const unsigned int new_z = static_cast<unsigned int>(required_z);

    const size_t incoming_threads =
        static_cast<size_t>(std::max<unsigned int>(1u, threads[0])) *
        static_cast<size_t>(std::max<unsigned int>(1u, threads[1])) *
        static_cast<size_t>(std::max<unsigned int>(1u, threads[2]));

    const unsigned int new_x = std::max<unsigned int>(
        1u,
        static_cast<unsigned int>(std::bit_floor(incoming_threads / new_z))
    );

    threads = { new_x, 1u, new_z };

    const char* title = message.empty() ? "Virtual grid bucket capacity check" : message.c_str();
    std::printf(
        "[Pass] %s\n"
        "       Virtual grid     : [%zu, %zu] (dx=%.3e, dy=%.3e)\n"
        "       Peak bucket      : %zu elements (<= %u)\n"
        "       Configured grid  : [%u, 1, 1]\n"
        "       Configured block : [%u, 1, %u]\n"
        "------------------------------------------------------------------------------\n",
        title,
        nx, ny, static_cast<double>(config.dx), static_cast<double>(config.dy),
        max_elems_in_bucket, effective_max_z,
        blocks[0],
        threads[0], threads[2]
    );
}
/*
template <typename T1>
void validate_bucket_capacity(
    const csr_hash_class& edge_hash,
    const spatial_virtual_grid::vGridConfig<T1>& config,
    std::array<myUint, 3>& threads,
    const unsigned int max_threads_z,
    const unsigned int max_threads_per_block,
    const std::string& message
) {
    std::array<myUint, 3> dummy_blocks{1u, 1u, 1u};
    validate_bucket_capacity(
        edge_hash, config, threads, dummy_blocks,
        max_threads_z, max_threads_per_block, message
    );
}*/

template void validate_bucket_capacity<float>(
    const csr_hash_class&, const vGridConfig<float>&,
    std::array<myUint, 3>&, std::array<myUint, 3>&,
    const unsigned int, const unsigned int, const std::string&
);
template void validate_bucket_capacity<double>(
    const csr_hash_class&, const vGridConfig<double>&,
    std::array<myUint, 3>&, std::array<myUint, 3>&,
    const unsigned int, const unsigned int, const std::string&
);

} // namespace spatial_virtual_grid
