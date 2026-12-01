#ifndef GET_THREAD_AND_BLOCK_N_H
#define GET_THREAD_AND_BLOCK_N_H

#include <bit>
#include <cstddef>
#include <utility>
#include <algorithm>
#include <array>

using ThreadType = std::array<unsigned int, 3>;

std::pair<ThreadType, ThreadType> get_threads_N_f(
    auto threads,
    auto blocks,
    auto max_threads_per_block,
    auto WARP_N,
    auto cell_N
) {
    if (cell_N == 0) {
        return { ThreadType{WARP_N, 1, 1}, ThreadType{1, 1, 1} };
    }

    const size_t total_threads =
        static_cast<size_t>(threads[0]) * threads[1] * threads[2] *
        static_cast<size_t>(blocks[0])  * blocks[1]  * blocks[2];

    ThreadType threads_per_block = threads;
    ThreadType blocks_per_grid   = blocks;

    if (cell_N <= max_threads_per_block) {
        unsigned int t = static_cast<unsigned int>(std::bit_ceil(static_cast<size_t>(cell_N)));
        t = std::clamp<unsigned int>(t, WARP_N, max_threads_per_block);
        threads_per_block = { t, 1, 1 };
        blocks_per_grid   = { 1, 1, 1 };
    }
    else if (total_threads > cell_N) {
        threads_per_block = { max_threads_per_block, 1, 1 };
        unsigned int n = static_cast<unsigned int>(
            (cell_N + max_threads_per_block - 1) / max_threads_per_block
        );
        blocks_per_grid = { n, 1, 1 };
    }
    else {
        // 確保自訂區塊大小亦為 2 的冪次且落於 [WARP_N, max_threads_per_block]
        size_t raw_t = std::max<size_t>(1, threads[0]);
        unsigned int t = static_cast<unsigned int>(std::bit_ceil(raw_t));
        t = std::clamp<unsigned int>(t, WARP_N, max_threads_per_block);

        unsigned int max_needed_blocks = static_cast<unsigned int>((cell_N + t - 1) / t);
        unsigned int b = std::clamp<unsigned int>(blocks[0], 1u, max_needed_blocks);

        threads_per_block = { t, 1, 1 };
        blocks_per_grid   = { b, 1, 1 };
    }

    return std::make_pair(threads_per_block, blocks_per_grid);
}

#endif // GET_THREAD_AND_BLOCK_N_H
