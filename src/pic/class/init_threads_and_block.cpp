#include "class.h"

template <typename T1>
void doggo_pipi<T1>::init_threads_and_block() {
    std::printf("+++ %s ...\n", __FUNCTION__);

    // 清空上一輪可能殘留的週期節點顏色配置，確保 Pass 1 建立初值、Pass 2 保留特化值
    periodic_node_color_threads.clear();
    periodic_node_color_blocks.clear();

    // 純預設佔位初值 (僅供 Pass 1 Probe 產生暫存 IR)：
    //   - 1D 預設 {256, 1, 1} 為 2 的冪次，滿足 Pass 1 jacobi_check 樹狀歸約驗證。
    //   - XXZ 預設 {8, 1, 32} 乘積為 256，供 check::hash_table 驗證並寫入所需 Z 軸桶寬；
    //     所有 Kernel 的最終 (threads, blocks) 皆於 Pass 1 探測後由 pic::autotune_from_probe_ptx 獨立覆寫。
    constexpr threadTy default_1d_threads { 256u, 1u,  1u };
    constexpr threadTy default_xxz_threads{   8u, 1u, 32u };
    constexpr threadTy default_blocks     {   1u, 1u,  1u };

    // --- Leapfrog (X / V / V0 共用) ---
    threads_per_block_leapfrog          = default_1d_threads;
    blocks_per_grid_leapfrog            = default_blocks;

    // --- Subtract Q0 ---
    threads_per_block_Q0                = default_1d_threads;
    blocks_per_grid_Q0                  = default_blocks;

    // --- FEM 各支獨立 1D Kernels ---
    threads_per_block_fem_lsm           = default_1d_threads;
    blocks_per_grid_fem_lsm             = default_blocks;

    threads_per_block_fem_diag          = default_1d_threads;
    blocks_per_grid_fem_diag            = default_blocks;

    threads_per_block_fem_v01v02        = default_1d_threads;
    blocks_per_grid_fem_v01v02          = default_blocks;

    threads_per_block_fem_E             = default_1d_threads;
    blocks_per_grid_fem_E               = default_blocks;

    threads_per_block_fem_jacobi_res    = default_1d_threads;
    blocks_per_grid_fem_jacobi_res      = default_blocks;

    threads_per_block_fem_jacobi_step   = default_1d_threads;
    blocks_per_grid_fem_jacobi_step     = default_blocks;

    threads_per_block_fem_jacobi_check  = default_1d_threads;
    blocks_per_grid_fem_jacobi_check    = default_blocks;

    // --- 2D (XXZ) 空間桶搜尋 Kernels ---
    weight_threads                      = default_xxz_threads;
    weight_blocks                       = default_blocks;

    periodic_boundary0_threads          = default_xxz_threads;
    periodic_boundary0_blocks           = default_blocks;

    periodic_boundary1_threads          = default_xxz_threads;
    periodic_boundary1_blocks           = default_blocks;

    rebounce_boundary0_threads          = default_xxz_threads;
    rebounce_boundary0_blocks           = default_blocks;

    rebounce_boundary1_threads          = default_xxz_threads;
    rebounce_boundary1_blocks           = default_blocks;

    // --- Accelerate (依模式給定 XXZ 或 1D 初值) ---
    threads_per_block_acc               = (accelerate_type == "const_q_mass")
                                              ? default_xxz_threads
                                              : default_1d_threads;
    blocks_per_grid_acc                 = default_blocks;
}

template void doggo_pipi<double>::init_threads_and_block();
template void doggo_pipi<float>::init_threads_and_block();
