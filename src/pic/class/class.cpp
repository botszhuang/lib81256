#include "class.h"
#include "pic/run.h"
#include "hash_table/spatial_virtual_grid.h"
#include "func.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <string>
#include <type_traits>
#include <vector>

#define PRINT(var) std::cout << #var << " = " << var << std::endl;

template <typename T1>
Pic<T1>::Pic() {
    printf("hello %s ...\n", __FUNCTION__);

    max_threads_z = WARP_N;
    constexpr unsigned int default_1d_threads = 256u;
    const unsigned int x_threads = std::max<unsigned int>(1u, default_1d_threads / max_threads_z);

    threads = {default_1d_threads, 1, 1};
    blocks  = {WARP_N, 1, 1};

    periodic_boundary_threads = {x_threads, 1, max_threads_z};
    periodic_boundary_blocks  = {WARP_N, 1, 1};
    rebounce_boundary_threads = {x_threads, 1, max_threads_z};
    rebounce_boundary_blocks  = {WARP_N, 1, 1};

    weight_threads = periodic_boundary_threads;
    weight_blocks  = periodic_boundary_blocks;

    threads_per_block_fem_cell_N = {default_1d_threads, 1, 1};
    blocks_per_grid_fem_cell_N   = {WARP_N, 1, 1};

    threads_per_block_node_N     = {default_1d_threads, 1, 1};
    blocks_per_grid_node_N       = {WARP_N, 1, 1};

    virtual_box_padding_ratio = static_cast<T1>(0.1);
    boundary_padding_ratio    = static_cast<T1>(1.0);
    in_cell_eps = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    jacobi_rtol = static_cast<T1>(0);
    jacobi_atol = static_cast<T1>(0);
    max_jacobi_iter       = 0;
    jacobi_check_interval = 0;

    loop_N          = 0;
    particle_number = 0;
    node_number     = 0;
    print_interval  = 5;
    dimension       = 2;
    dt              = static_cast<T1>(0.1);
    output_dir      = "./output";
}

template <typename T1>
Pic<T1>::~Pic() {
    printf("ending %s ...\n", __FUNCTION__);
}

template <typename T1>
void Pic<T1>::run() {
    using Clock = std::chrono::steady_clock;

    auto record_timestamp = [](const char* label) {
        const std::time_t now_c = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm datetime{};
        localtime_r(&now_c, &datetime);
        char buf[64]{};
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &datetime);
        std::printf("[Time] %-24s : %s\n", label, buf);
        return Clock::now();
    };

    auto elapsed_sec = [](const Clock::time_point& t0, const Clock::time_point& t1) {
        return std::chrono::duration<double>(t1 - t0).count();
    };

    const auto t_start = record_timestamp("Simulation setup start");
    printf("running %s ...\n", __FUNCTION__);

    // 1. 核心與網格尺寸檢查
    check_core_and_grid_size();

    // 2. 粒子陣列尺寸與質量非零檢查
    check_particle_profile();

    // 3. 數值容許誤差與 Jacobi 參數檢查／自動預設
    set_jacobi_parameters();

    // 4. 網格拓撲檢查與固定電位節點尾端重排
    validate_mesh_nodes(node_number, dimension, node, triangle_nodes, global_edge);
    move_fixed_nodes_to_end();
    check_boundary_edges();
    pic_func::print_nodes_reordered(*this);
    pic_func::print_triangles_reordered(*this);
    pic_func::print_edges_reordered(*this);

    init_solver_and_launch_defaults();

    PRINT(particle_number);
    PRINT(print_interval);
    PRINT(dt);
    PRINT(boundary_padding_ratio);
    PRINT(in_cell_eps);
    PRINT(jacobi_rtol);
    PRINT(jacobi_atol);
    PRINT(max_jacobi_iter);
    PRINT(X.size());
    PRINT(V.size());
    PRINT(A.size());
    PRINT(node_number);
    PRINT(free_node_number);
    PRINT(fixed_node_number);
    PRINT(node.size());
    PRINT(global_edge.size());
    PRINT(periodic_edge_index_pairs.size());
    PRINT(triangle_nodes.size());

    spatial_virtual_grid::calculate_virtual_grid_size<T1>(virtual_grid_size, node_number);
    auto config = spatial_virtual_grid::create_config(node, virtual_grid_size[0], virtual_grid_size[1]);

    check_hash_table(config);

    rho.assign(node_number, static_cast<T1>(0));

    init_periodic_node_color(periodic_edge_node_list, periodic_node_pairs, this->node_number);

    // 1D FEM Kernel 預設以 256 為單一 Block 執行緒安全上限，避免高暫存器雙精度 Kernel 超標
    const unsigned int safe_1d_max_threads = std::min<unsigned int>(max_threads_per_block, 256u);

    std::tie(threads_per_block_fem_cell_N, blocks_per_grid_fem_cell_N) = get_threads_N_f(
        threads, blocks,
        safe_1d_max_threads, WARP_N,
        triangle_nodes.size() / 3
    );

    std::tie(threads_per_block_node_N, blocks_per_grid_node_N) = get_threads_N_f(
        threads, blocks,
        safe_1d_max_threads, WARP_N,
        free_node_number
    );

    // ========== GENERATE and RUN PTX CODE ==========

    const auto t_ptx = record_timestamp("PTX codegen start");
    std::string ptxCode = pic::codegen(*this, config);

    const auto t_run = record_timestamp("GPU simulation start");
    pic::run(*this, config, ptxCode);

    const auto t_end = record_timestamp("Simulation finished");
    std::printf("\n=== Execution Timing Summary ===\n");
    std::printf("Host mesh & hash setup elapsed time : %.4f seconds\n", elapsed_sec(t_start, t_ptx));
    std::printf("PTX code generation elapsed time    : %.4f seconds\n", elapsed_sec(t_ptx,   t_run));
    std::printf("Leapfrog GPU run elapsed time       : %.4f seconds\n", elapsed_sec(t_run,   t_end));
    std::printf("Total simulation elapsed time       : %.4f seconds\n", elapsed_sec(t_start, t_end));
}

template class Pic<double>;
template class Pic<float>;
