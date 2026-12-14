#include "class.h"
#include "func.h"
#include "autotune.h"
#include "check/check.h"
#include "gemoetry/pic_gemoetry.h"
#include "pic/run.h"
#include "hash_table/spatial_virtual_grid.h"
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <string>
#include <type_traits>

namespace {

std::chrono::steady_clock::time_point record_timestamp(const char* label) {
    const std::time_t now_c = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm datetime{};
    localtime_r(&now_c, &datetime);
    char buf[64]{};
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &datetime);
    std::printf("[Time] %-24s : %s\n", label, buf);
    return std::chrono::steady_clock::now();
}

double elapsed_sec(const std::chrono::steady_clock::time_point& t0, const std::chrono::steady_clock::time_point& t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

template <typename SimT>
void log_simulation_summary(const SimT& sim) {
    #define log_param(name, val) { std::cout << name << " = " << val << '\n'; }

    log_param("particle_number", sim.particle_number);
    log_param("print_interval", sim.print_interval);
    log_param("dt", sim.dt);
    log_param("boundary_padding_ratio", sim.boundary_padding_ratio);
    log_param("in_cell_eps", sim.in_cell_eps);
    log_param("jacobi_max_res", sim.jacobi_max_res);
    log_param("jacobi_omega", sim.jacobi_omega);
    log_param("max_jacobi_iter", sim.max_jacobi_iter);
    log_param("X.size()", sim.X.size());
    log_param("V.size()", sim.V.size());
    log_param("A.size()", sim.A.size());
    log_param("node_number", sim.node_number);
    log_param("free_node_number", sim.free_node_number);
    log_param("fixed_node_number", sim.fixed_node_number);
    log_param("node.size()", sim.node.size());
    log_param("global_edge.size()", sim.global_edge.size());
    log_param("periodic_edge_index_pairs.size()", sim.periodic_edge_index_pairs.size());
    log_param("triangle_nodes.size()", sim.triangle_nodes.size());

    #undef log_param
}

template <typename SimT>
void log_launch_config(const SimT& sim) {
    #define PRINT_THREAD_CONFIG(threads, blocks) \
        (threads)[0], (threads)[1], (threads)[2], (blocks)[0], (blocks)[1], (blocks)[2]

    std::printf(
        "\n[Final Specialized Launch Config]\n"
        "                          threads    | blocks\n"
        "       leapfrog         = [%u %u %u] | [%u %u %u]\n"
        "       acc              = [%u %u %u] | [%u %u %u]\n"
        "       weight           = [%u %u %u] | [%u %u %u]\n"
        "       BP0              = [%u %u %u] | [%u %u %u]\n"
        "       BP1              = [%u %u %u] | [%u %u %u]\n"
        "       BW0              = [%u %u %u] | [%u %u %u]\n"
        "       BW1              = [%u %u %u] | [%u %u %u]\n"
        "       Q0               = [%u %u %u] | [%u %u %u]\n"
        "       fem_lsm          = [%u %u %u] | [%u %u %u]\n"
        "       fem_diag         = [%u %u %u] | [%u %u %u]\n"
        "       fem_v01v02       = [%u %u %u] | [%u %u %u]\n"
        "       fem_E            = [%u %u %u] | [%u %u %u]\n"
        "       fem_jacobi_res   = [%u %u %u] | [%u %u %u]\n"
        "       fem_jacobi_step  = [%u %u %u] | [%u %u %u]\n"
        "       fem_jacobi_check = [%u %u %u] | [%u %u %u]\n",
        PRINT_THREAD_CONFIG(sim.threads_per_block_leapfrog,         sim.blocks_per_grid_leapfrog),
        PRINT_THREAD_CONFIG(sim.threads_per_block_acc,              sim.blocks_per_grid_acc),
        PRINT_THREAD_CONFIG(sim.weight_threads,                     sim.weight_blocks),
        PRINT_THREAD_CONFIG(sim.periodic_boundary0_threads,         sim.periodic_boundary0_blocks),
        PRINT_THREAD_CONFIG(sim.periodic_boundary1_threads,         sim.periodic_boundary1_blocks),
        PRINT_THREAD_CONFIG(sim.rebounce_boundary0_threads,         sim.rebounce_boundary0_blocks),
        PRINT_THREAD_CONFIG(sim.rebounce_boundary1_threads,         sim.rebounce_boundary1_blocks),
        PRINT_THREAD_CONFIG(sim.threads_per_block_Q0,               sim.blocks_per_grid_Q0),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_lsm,          sim.blocks_per_grid_fem_lsm),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_diag,         sim.blocks_per_grid_fem_diag),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_v01v02,       sim.blocks_per_grid_fem_v01v02),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_E,            sim.blocks_per_grid_fem_E),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_jacobi_res,   sim.blocks_per_grid_fem_jacobi_res),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_jacobi_step,  sim.blocks_per_grid_fem_jacobi_step),
        PRINT_THREAD_CONFIG(sim.threads_per_block_fem_jacobi_check, sim.blocks_per_grid_fem_jacobi_check)
    );

    for (std::size_t c = 0; c < sim.periodic_node_color_threads.size(); ++c) {
        std::printf(
            "       periodic_sum_%-3zu = [%u %u %u] | [%u %u %u]\n",
            c,
            PRINT_THREAD_CONFIG(sim.periodic_node_color_threads[c], sim.periodic_node_color_blocks[c])
        );
    }
    std::puts("------------------------------------------------------------------------------");

    #undef PRINT_THREAD_CONFIG
}

} // namespace

template <typename T1>
doggo_pipi<T1>::doggo_pipi() {
    std::printf("hello %s ...\n", __FUNCTION__);

    max_threads_z = WARP_N;

    virtual_box_padding_ratio = static_cast<T1>(0.1);
    boundary_padding_ratio    = static_cast<T1>(1.0);
    in_cell_eps               = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    jacobi_max_res            = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    jacobi_omega              = static_cast<T1>(0.8);
    max_jacobi_iter           = 50000;
    jacobi_check_interval     = 5;

    loop_N          = 0;
    particle_number = 0;
    node_number     = 0;
    print_interval  = 5;
    dimension       = 2;
    dt              = static_cast<T1>(0.1);
    output_dir      = "./output";
}

template <typename T1>
doggo_pipi<T1>::~doggo_pipi() {
    std::printf("ending %s ...\n", __FUNCTION__);
}

template <typename T1>
void doggo_pipi<T1>::doggo_pipi_run() {
    const auto t_start = record_timestamp("Simulation setup start");
    std::printf("running %s ...\n", __FUNCTION__);

    pic::check::core_size(*this);
    pic::geometry::check::grid_size(*this);
    pic::check::particle_profile(*this);
    set_jacobi_parameters();

    pic::geometry::check::mesh_nodes(node_number, dimension, node, triangle_nodes, global_edge);
    pic::geometry::move_fixed_nodes_to_end(*this);
    pic::geometry::check::boundary_edges(*this);
    pic::geometry::print::reordered_mesh(*this);

    has_background_Q0 = do_compute_Q0();
    pic::check::net_charge(*this);

    init_threads_and_block();

    spatial_virtual_grid::calculate_virtual_grid_size<T1>(virtual_grid_size, node_number);
    auto config = spatial_virtual_grid::create_config(node, virtual_grid_size[0], virtual_grid_size[1]);
    pic::geometry::check::hash_table(*this, config);
    rho.assign(node_number, static_cast<T1>(0));
    pic::geometry::init_periodic_node_color(*this, periodic_edge_node_list, periodic_node_pairs, this->node_number);

    const auto t_ptx = record_timestamp("PTX two-pass codegen");

    // Pass 1: 探測各支 Kernel 真實暫存器用量，獨立更新每支 Kernel 最佳 (threads, blocks)
    std::puts("\n=== [Pass 1/2] Generating Probe PTX for Hardware Register Inspection ===");
    const std::string probe_ptx = pic::codegen(*this, config, /*is_probe=*/true);
    pic::autotune_from_probe_ptx(*this, probe_ptx);
    log_launch_config(*this);

    // Pass 2: 使用特化後的每支 Kernel 專屬 (threads, blocks) 重新產生 100% ConstantInt Hardcode PTX
    std::puts("\n=== [Pass 2/2] Specializing Hardcoded LLVM IR -> PTX ===");
    const std::string ptx_code = pic::codegen(*this, config, /*is_probe=*/false);

    log_simulation_summary(*this);

    const auto t_run = record_timestamp("GPU simulation start");
    pic::run(*this, config, ptx_code);

    const auto t_end = record_timestamp("Simulation finished");
    std::printf("\n=== Execution Timing Summary ===\n");
    std::printf("Host mesh & hash setup elapsed time : %.4f seconds\n", elapsed_sec(t_start, t_ptx));
    std::printf("PTX two-pass codegen elapsed time   : %.4f seconds\n", elapsed_sec(t_ptx,   t_run));
    std::printf("Leapfrog GPU run elapsed time       : %.4f seconds\n", elapsed_sec(t_run,   t_end));
    std::printf("Total simulation elapsed time       : %.4f seconds\n", elapsed_sec(t_start, t_end));
}

template class doggo_pipi<double>;
template class doggo_pipi<float>;
