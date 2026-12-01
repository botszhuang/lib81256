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
    const unsigned int max_threads_z,
    const unsigned int max_threads_per_block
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

    constexpr unsigned int CUDA_MAX_BLOCK_DIM_Z = 64u;
    const unsigned int effective_max_z = std::min<unsigned int>(
        std::max<unsigned int>(1u, max_threads_z),
        std::min<unsigned int>(CUDA_MAX_BLOCK_DIM_Z, max_threads_per_block)
    );
    const size_t required_z = std::bit_ceil(max_elems_in_bucket);

    if (max_elems_in_bucket > effective_max_z || required_z > CUDA_MAX_BLOCK_DIM_Z) {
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

    constexpr unsigned int SAFE_TARGET_THREADS_PER_BLOCK = 256u;
    const unsigned int target_block_threads = std::min<unsigned int>(
        std::max<unsigned int>(1u, max_threads_per_block),
        SAFE_TARGET_THREADS_PER_BLOCK
    );
    const unsigned int max_safe_x = std::max<unsigned int>(1u, target_block_threads / new_z);

    unsigned int req_x = (threads[0] > 0) ? threads[0] : max_safe_x;
    req_x = static_cast<unsigned int>(std::bit_floor(req_x));
    if (req_x == 0) req_x = 1u;

    threads[0] = std::min<unsigned int>(req_x, max_safe_x);
    threads[1] = 1u;
    threads[2] = new_z;

    std::printf(
        "[Pass] Virtual grid [%zu, %zu] (dx=%.3e, dy=%.3e): peak bucket has %zu elements (<= %u). Configured block = [%u, 1, %u] (%u threads).\n",
        nx, ny, static_cast<double>(config.dx), static_cast<double>(config.dy),
        max_elems_in_bucket, effective_max_z, threads[0], threads[2], threads[0] * threads[2]
    );
}

template void validate_bucket_capacity<float>(const csr_hash_class&, const vGridConfig<float>&, std::array<myUint, 3>&, const unsigned int, const unsigned int);
template void validate_bucket_capacity<double>(const csr_hash_class&, const vGridConfig<double>&, std::array<myUint, 3>&, const unsigned int, const unsigned int);

} // namespace spatial_virtual_grid
