#ifndef PIC_PERIODIC_SUM_CODEGEN_H
#define PIC_PERIODIC_SUM_CODEGEN_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/weight/codegen.h"
#include <cstddef>
#include <cstdio>

namespace pic::periodic_sum {

template <typename T1>
inline void codegen(
    llvm::Module &m,
    doggo_pipi<T1> &g0,
    llvm::Type *doubleTy,
    llvm::Type *intTy
) {
    const bool has_periodic = !g0.periodic_edge_node_list.empty();
    if (!has_periodic) {
        return;
    }

    const auto &periodic_node_color = g0.periodic_node_color;
    const size_t num_colors = periodic_node_color.size();

    puts("-------- [ codegen : add periodic boundary ]----------");

    constexpr threadTy default_1d_threads{ 256u, 1u, 1u };
    constexpr threadTy default_blocks    {   1u, 1u, 1u };

    ::codegen::weight::periodic::vars<T1> SUM_P_vars{
        .m                 = m,
        .particle_N        = 0,
        .group_size        = 2,
        .threads_per_block = default_1d_threads,
        .blocks_per_grid   = default_blocks,
        .doubleTy          = doubleTy,
        .intTy             = intTy,
        .unroll_N          = 1,
        .enable            = has_periodic
    };

    auto &threads = g0.periodic_node_color_threads;
    auto &blocks  = g0.periodic_node_color_blocks;

    // Pass 1 建立預設佔位初值；Pass 2 保留各顏色群組獨立 Autotune 後的特化值
    const bool already_tuned = (threads.size() == num_colors) && (blocks.size() == num_colors);
    if (!already_tuned) {
        threads.assign(num_colors, default_1d_threads);
        blocks.assign(num_colors, default_blocks);
    }

    for (size_t i = 0; i < num_colors; ++i) {
        const auto group_size = periodic_node_color[i].element_size;
        const auto num_groups = (group_size > 0)
            ? (periodic_node_color[i].index_list.size() / group_size)
            : size_t(0);

        if (!already_tuned && num_groups == 0) {
            threads[i] = { 1u, 1u, 1u };
            blocks[i]  = { 1u, 1u, 1u };
        }

        SUM_P_vars.threads_per_block = threads[i];
        SUM_P_vars.blocks_per_grid   = blocks[i];
        SUM_P_vars.group_size        = static_cast<myUint>(group_size);
        SUM_P_vars.particle_N        = num_groups;
        SUM_P_vars.enable            = has_periodic && (num_groups > 0);

        ::codegen::weight::periodic::func SUM_P(
            static_cast<unsigned int>(i), nullptr, SUM_P_vars.enable
        );
        SUM_P_vars.func_name = SUM_P.name();

        if (SUM_P_vars.enable) {
            ::codegen::weight::periodic::codegen(&SUM_P_vars);
            api::gpu_meta_data(m, SUM_P.name(), SUM_P_vars.threads_per_block);
        }
    }
}

} // namespace pic::periodic_sum

#endif // PIC_PERIODIC_SUM_CODEGEN_H
