#ifndef PIC_AUTOTUNE_H
#define PIC_AUTOTUNE_H

#include "pic/run.h"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>

namespace pic::autotune {

    // 計算 locker::select_flag_type 對應的每 X 執行緒靜態 Shared Memory 元素大小 (i32 = 4B, i64 = 8B)
    inline constexpr std::size_t locker_flag_bytes(std::size_t particle_N) noexcept {
        return (particle_N > UINT32_MAX) ? 8u : 4u;
    }

    // =========================================================================
    // 1. Leapfrog (唯一共用一組 threads & blocks 的群組：X / V / V0)
    // =========================================================================
    inline void leapfrog(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.particle_number == 0) { return; }

        ::codegen::leapfrog::X::func    X_f (probe_mod, true);
        ::codegen::leapfrog::X::V0_func V0_f(probe_mod, true);

        const int max_tpb_lf = std::min({
            user_max_tpb,
            api::func::attr::max_threads_per_block(X_f),
            api::func::attr::max_threads_per_block(V0_f)
        });

        std::tie(g0.threads_per_block_leapfrog, g0.blocks_per_grid_leapfrog) =
            api::suggested::threads_1d_per_block(
                g0.particle_number, X_f, dev,
                /*prefer_larger_block_on_tie=*/false,
                /*use_grid_stride_loop=*/true,
                "leapfrog (X / V / V0)",
                /*require_power_of_two=*/false,
                max_tpb_lf
            );
    }

    // =========================================================================
    // 2. Accelerate：分拆成 acc_const_q_mass 與 acc_A_f 兩支獨立函式，
    //    皆寫入 g0.threads_per_block_acc / g0.blocks_per_grid_acc，於外層以 if 擇一呼叫
    // =========================================================================

    // 2a. 2D (XXZ) 空間桶電場插值加速度：const_q_mass
    inline void acc_const_q_mass(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.particle_number == 0) { return; }

        ::codegen::accelerate::const_q_mass::func A_cqm_f(probe_mod, true);
        const unsigned int fixed_tz  = g0.threads_per_block_acc[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.threads_per_block_acc, g0.blocks_per_grid_acc) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, fixed_tz, A_cqm_f, dev,
                /*prefer_larger_block_on_tie=*/false,
                /*use_grid_stride_loop=*/true,
                "acc (const_q_mass, XXZ)",
                /*require_power_of_two=*/true,
                user_max_tpb,
                flag_bytes
            );
    }

    // 2b. 1D 簡諧運動測試加速度：A_f
    inline void acc_A_f(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.particle_number == 0) { return; }

        ::codegen::leapfrog::A::func A_f(probe_mod, true);
        std::tie(g0.threads_per_block_acc, g0.blocks_per_grid_acc) =
            api::suggested::threads_1d_per_block(
                g0.particle_number, A_f, dev,
                /*prefer_larger_block_on_tie=*/false,
                /*use_grid_stride_loop=*/true,
                "acc (A_f, 1D)",
                /*require_power_of_two=*/false,
                user_max_tpb
            );
    }

    // =========================================================================
    // 3. Weight & Boundaries (每支 XXZ Kernel 各自擁有獨立的 threads & blocks)
    // =========================================================================

    inline void weight(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.node.empty() || g0.node_number == 0 || g0.particle_number == 0) { return; }

        ::codegen::weight::func W_f(probe_mod, true);
        const unsigned int fixed_tz  = g0.weight_threads[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.weight_threads, g0.weight_blocks) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, fixed_tz, W_f, dev,
                false, true, "weight (XXZ)",
                true, user_max_tpb, flag_bytes
            );
    }

    inline void periodic_boundary0(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.periodic_edge_node_list.empty() || g0.particle_number == 0) { return; }

        ::codegen::boundary::periodic::func BP0_f(probe_mod, true);
        const unsigned int tz0       = g0.periodic_boundary0_threads[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.periodic_boundary0_threads, g0.periodic_boundary0_blocks) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, tz0, BP0_f, dev,
                false, true, "periodic_boundary_0 (BP0, XXZ)",
                true, user_max_tpb, flag_bytes
            );
    }

    inline void periodic_boundary1(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.periodic_edge_node_list.empty() || g0.particle_number == 0) { return; }

        ::codegen::boundary::periodic::func BP1_f(probe_mod, true, "boundary_periodic_1");
        const unsigned int tz1       = g0.periodic_boundary1_threads[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.periodic_boundary1_threads, g0.periodic_boundary1_blocks) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, tz1, BP1_f, dev,
                false, true, "periodic_boundary_1 (BP1, XXZ)",
                true, user_max_tpb, flag_bytes
            );
    }

    inline void rebounce_boundary0(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.rebounce_edge_node_list.empty() || g0.particle_number == 0) { return; }

        ::codegen::boundary::rebounce::func BW0_f(probe_mod, true);
        const unsigned int tz0       = g0.rebounce_boundary0_threads[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.rebounce_boundary0_threads, g0.rebounce_boundary0_blocks) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, tz0, BW0_f, dev,
                false, true, "rebounce_boundary_0 (BW0, XXZ)",
                true, user_max_tpb, flag_bytes
            );
    }

    inline void rebounce_boundary1(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.rebounce_edge_node_list.empty() || g0.particle_number == 0) { return; }

        ::codegen::boundary::rebounce::func BW1_f(probe_mod, true, "boundary_rebounce_1");
        const unsigned int tz1       = g0.rebounce_boundary1_threads[2];
        const std::size_t flag_bytes = locker_flag_bytes(g0.particle_number);

        std::tie(g0.rebounce_boundary1_threads, g0.rebounce_boundary1_blocks) =
            api::suggested::threads_xxz_per_block(
                g0.particle_number, tz1, BW1_f, dev,
                false, true, "rebounce_boundary_1 (BW1, XXZ)",
                true, user_max_tpb, flag_bytes
            );
    }

    // =========================================================================
    // 4. Subtract Q0 & Periodic Sum (每支 1D Kernel 各自擁有獨立的 threads & blocks)
    // =========================================================================

    inline void subtract_Q0(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (!g0.has_background_Q0 || g0.node_number == 0) { return; }

        ::codegen::subtract_Q0::func Q0_f(probe_mod, true);
        std::tie(g0.threads_per_block_Q0, g0.blocks_per_grid_Q0) =
            api::suggested::threads_1d_per_block(
                g0.node_number, Q0_f, dev,
                false, true, "subtract_Q0",
                false, user_max_tpb
            );
    }

    inline void periodic_sum(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.periodic_edge_node_list.empty()) { return; }

        const std::size_t num_colors = g0.periodic_node_color.size();
        for (std::size_t c = 0; c < num_colors; ++c) {
            const auto group_size = g0.periodic_node_color[c].element_size;
            const auto num_groups = (group_size > 0)
                ? (g0.periodic_node_color[c].index_list.size() / group_size)
                : std::size_t(0);
            if (num_groups == 0) {
                continue;
            }

            ::codegen::weight::periodic::func sum_p_f(
                static_cast<unsigned int>(c), probe_mod, true
            );

            std::tie(g0.periodic_node_color_threads[c], g0.periodic_node_color_blocks[c]) =
                api::suggested::threads_1d_per_block(
                    num_groups, sum_p_f, dev,
                    false, true, sum_p_f.name(),
                    false, user_max_tpb
                );
        }
    }

    // =========================================================================
    // 5. FEM Kernels (7 支 Kernel 全數拆開，各自擁有獨立最佳化的 threads & blocks)
    // =========================================================================

    inline void fem_lsm(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        const std::size_t cell_N = g0.triangle_nodes.size() / 3;
        if (cell_N == 0) { return; }

        ::codegen::fem::local_stiffness_matrix::func LSM_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_lsm, g0.blocks_per_grid_fem_lsm) =
            api::suggested::threads_1d_per_block(
                cell_N, LSM_f, dev,
                false, true, "fem_lsm",
                false, user_max_tpb
            );
    }

    inline void fem_diag(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        const std::size_t cell_N = g0.triangle_nodes.size() / 3;
        if (cell_N == 0) { return; }

        ::codegen::fem::diag::func diag_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_diag, g0.blocks_per_grid_fem_diag) =
            api::suggested::threads_1d_per_block(
                cell_N, diag_f, dev,
                false, true, "fem_diag",
                false, user_max_tpb
            );
    }

    inline void fem_v01v02(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        const std::size_t cell_N = g0.triangle_nodes.size() / 3;
        if (cell_N == 0) { return; }

        ::codegen::fem::V01V02::func V01V02_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_v01v02, g0.blocks_per_grid_fem_v01v02) =
            api::suggested::threads_1d_per_block(
                cell_N, V01V02_f, dev,
                false, true, "fem_v01v02",
                false, user_max_tpb
            );
    }

    inline void fem_E(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        const std::size_t cell_N = g0.triangle_nodes.size() / 3;
        if (cell_N == 0) { return; }

        ::codegen::fem::E::func E_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_E, g0.blocks_per_grid_fem_E) =
            api::suggested::threads_1d_per_block(
                cell_N, E_f, dev,
                false, true, "fem_E",
                false, user_max_tpb
            );
    }

    inline void fem_jacobi_res(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        const std::size_t cell_N = g0.triangle_nodes.size() / 3;
        if (cell_N == 0) { return; }

        ::codegen::fem::jacobi::residual::func jacobi_res_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_jacobi_res, g0.blocks_per_grid_fem_jacobi_res) =
            api::suggested::threads_1d_per_block(
                cell_N, jacobi_res_f, dev,
                false, true, "fem_jacobi_res",
                false, user_max_tpb
            );
    }

    inline void fem_jacobi_step(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.free_node_number == 0) { return; }

        ::codegen::fem::jacobi::update_phi::step::func jacobi_step_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_jacobi_step, g0.blocks_per_grid_fem_jacobi_step) =
            api::suggested::threads_1d_per_block(
                g0.free_node_number, jacobi_step_f, dev,
                false, true, "fem_jacobi_step",
                /*require_power_of_two=*/false,
                user_max_tpb
            );
    }

    inline void fem_jacobi_check(auto &g0, CUmodule probe_mod, CUdevice dev, int user_max_tpb) {
        if (g0.free_node_number == 0) { return; }

        const int user_max_tpb_pow2 = static_cast<int>(
            std::bit_floor(static_cast<unsigned int>(std::max(1, user_max_tpb)))
        );

        ::codegen::fem::jacobi::update_phi::check::func jacobi_check_f(probe_mod, true);
        std::tie(g0.threads_per_block_fem_jacobi_check, g0.blocks_per_grid_fem_jacobi_check) =
            api::suggested::threads_1d_per_block(
                g0.free_node_number, jacobi_check_f, dev,
                false, true, "fem_jacobi_check (pow2)",
                /*require_power_of_two=*/true,
                user_max_tpb_pow2,
                /*smem_bytes_per_tx=*/sizeof(std::int32_t)
            );
    }

} // namespace pic::autotune

namespace pic {

template <typename T1>
inline void autotune_from_probe_ptx(doggo_pipi<T1> &g0, const std::string &probe_ptx) {
    CUdevice  dev       = 0;
    CUcontext ctx       = nullptr;
    CUmodule  probe_mod = nullptr;

    CHECK_CUDA(cuInit(0));
    CHECK_CUDA(cuDeviceGet(&dev, 0));
    std::printf("[GPU] Device 0 : %s\n", api::DeviceGetName(dev).c_str());

    CHECK_CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK_CUDA(cuCtxSetCurrent(ctx));

    Run_NV_JIT_Compiler(probe_mod, probe_ptx);

    const int user_max_tpb = static_cast<int>(g0.max_threads_per_block);

    std::puts("\n--- [Pass 1/2] Probing Real Register Usage & Tuning Per-Kernel Launch Configs ---");

    // 1. Leapfrog (X / V / V0 共用)
    autotune::leapfrog(g0, probe_mod, dev, user_max_tpb);

    // 2. Accelerate：以 if 決定選用 const_q_mass (XXZ) 或 A_f (1D) 來產生 acc 的 threads & blocks
    if (g0.accelerate_type == "const_q_mass") {
        autotune::acc_const_q_mass(g0, probe_mod, dev, user_max_tpb);
    } else {
        autotune::acc_A_f(g0, probe_mod, dev, user_max_tpb);
    }

    // 3. Weight & Boundaries (各自獨立)
    autotune::weight            (g0, probe_mod, dev, user_max_tpb);
    autotune::periodic_boundary0(g0, probe_mod, dev, user_max_tpb);
    autotune::periodic_boundary1(g0, probe_mod, dev, user_max_tpb);
    autotune::rebounce_boundary0(g0, probe_mod, dev, user_max_tpb);
    autotune::rebounce_boundary1(g0, probe_mod, dev, user_max_tpb);

    // 4. Subtract Q0 & Periodic Sum (各自獨立)
    autotune::subtract_Q0       (g0, probe_mod, dev, user_max_tpb);
    autotune::periodic_sum      (g0, probe_mod, dev, user_max_tpb);

    // 5. FEM Kernels (7 支全數各自獨立)
    autotune::fem_lsm           (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_diag          (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_v01v02        (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_E             (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_jacobi_res    (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_jacobi_step   (g0, probe_mod, dev, user_max_tpb);
    autotune::fem_jacobi_check  (g0, probe_mod, dev, user_max_tpb);

    CHECK_CUDA(cuModuleUnload(probe_mod));
    CHECK_CUDA(cuDevicePrimaryCtxRelease(dev));
}

} // namespace pic

#endif // PIC_AUTOTUNE_H
