#include "class.h"
#include <algorithm>
#include <bit>
#include <type_traits>

template <typename T1>
void Pic<T1>::init_solver_and_launch_defaults() {
    if (jacobi_rtol == T1(0)) {
        jacobi_rtol = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    }
    if (jacobi_atol == T1(0)) {
        jacobi_atol = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-6) : static_cast<T1>(1.0e-12);
    }
    if (max_jacobi_iter == 0) {
        max_jacobi_iter = static_cast<int32_t>(std::clamp<size_t>(free_node_number * 25, 4000, 200000));
    }
    if (jacobi_check_interval == 0) {
        jacobi_check_interval = 5;
    }

    // 正規化 Grid/Block 維度 (確保無 0 維度，且 1D 粒子推進區塊不超過 max_threads_per_block)
    auto sanitize_dim3 = [](std::array<unsigned int, 3>& d) {
        for (int k = 0; k < 3; ++k) {
            if (d[k] == 0) d[k] = 1u;
        }
    };
    sanitize_dim3(threads);
    sanitize_dim3(blocks);
    sanitize_dim3(periodic_boundary_threads);
    sanitize_dim3(periodic_boundary_blocks);
    sanitize_dim3(rebounce_boundary_threads);
    sanitize_dim3(rebounce_boundary_blocks);
    sanitize_dim3(weight_threads);
    sanitize_dim3(weight_blocks);

    threads[1] = 1u;
    threads[2] = 1u;
    threads[0] = std::clamp<unsigned int>(static_cast<unsigned int>(std::bit_floor(threads[0])), 1u, max_threads_per_block);
    blocks[1]  = 1u;
    blocks[2]  = 1u;

    periodic_boundary_threads[1] = 1u;
    periodic_boundary_blocks[1]  = 1u;
    periodic_boundary_blocks[2]  = 1u;
    rebounce_boundary_threads[1] = 1u;
    rebounce_boundary_blocks[1]  = 1u;
    rebounce_boundary_blocks[2]  = 1u;
    weight_threads[1]            = 1u;
    weight_blocks[1]             = 1u;
    weight_blocks[2]             = 1u;
}

template void Pic<double>::init_solver_and_launch_defaults();
template void Pic<float>::init_solver_and_launch_defaults();
