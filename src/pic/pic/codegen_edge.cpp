#include "run.h"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace pic {

template <typename T1, typename configClass>
void codegen_edge(
    llvm::Module &m,
    Pic<T1> &g0,
    const configClass &config
) {
    const auto doubleTy = mapToLLVMtype(T1(0), m.getContext());
    const auto intTy = mapToLLVMtype(size_t(0), m.getContext());
    const auto particl_N = g0.particle_number;

    const bool has_periodic = !g0.periodic_edge_node_list.empty();
    const bool has_rebounce = !g0.rebounce_edge_node_list.empty();

    if (has_rebounce) {
        puts("-------- [ codegen : wall (BW0 / BW1) ]--------------");
        codegen::boundary::rebounce::func BW0(nullptr, has_rebounce);
        codegen::boundary::rebounce::func BW1(nullptr, has_rebounce, "boundary_rebounce_1");

        codegen::boundary::vars<T1> BW_vars = {
            .m                   = m,
            .particle_N          = particl_N,
            .threads_per_block   = g0.rebounce_boundary_threads,
            .blocks_per_grid     = g0.rebounce_boundary_blocks,
            .dim                 = g0.dimension,
            .doubleTy            = doubleTy,
            .intTy               = intTy,
            .config              = config,
            .edge_hash_table_max = g0.rebounce_edge_hash.table.size(),
            .label               = codegen::boundary::LABEL::rebounce_init,
            .func_name           = BW0.name(),
            .unroll_N            = 1,
            .enable              = has_rebounce
        };
        codegen::boundary::rebounce::codegen<T1>(&BW_vars);

        BW_vars.label     = codegen::boundary::LABEL::rebounce_second;
        BW_vars.func_name = BW1.name();
        codegen::boundary::rebounce::codegen<T1>(&BW_vars);
    }

    puts("-------- [ codegen : rho on nodes ]----------");
    const auto& periodic_node_color = g0.periodic_node_color;

    codegen::weight::func W;
    codegen::weight::vars<T1> W_vars{
        .m                 = m,
        .particle_N        = particl_N,
        .threads_per_block = g0.weight_threads,
        .blocks_per_grid   = g0.weight_blocks,
        .node_N_per_cell   = 3,
        .node_dim          = g0.dimension,
        .doubleTy          = doubleTy,
        .intTy             = intTy,
        .config            = config,
        .func_name         = W.name(),
        .unroll_N          = 1,
        .in_cell_eps       = g0.in_cell_eps
    };
    codegen::weight::codegen<T1>(&W_vars);
    api::gpu_meta_data(m, W.name(), W_vars.threads_per_block);

    if (has_periodic) {
        puts("-------- [ codegen : periodic boundary (BP0 / BP1) ]----------");
        codegen::boundary::periodic::func BP0(nullptr, has_periodic);
        codegen::boundary::periodic::func BP1(nullptr, has_periodic, "boundary_periodic_1");

        codegen::boundary::vars<T1> BP_vars {
            .m                   = m,
            .particle_N          = particl_N,
            .threads_per_block   = g0.periodic_boundary_threads,
            .blocks_per_grid     = g0.periodic_boundary_blocks,
            .dim                 = g0.dimension,
            .doubleTy            = doubleTy,
            .intTy               = intTy,
            .config              = config,
            .edge_hash_table_max = g0.periodic_edge_hash.table.size(),
            .label               = codegen::boundary::LABEL::periodic_init,
            .func_name           = BP0.name(),
            .unroll_N            = 1,
            .enable              = has_periodic
        };
        codegen::boundary::periodic::codegen<T1>(&BP_vars);

        BP_vars.label     = codegen::boundary::LABEL::periodic_second;
        BP_vars.func_name = BP1.name();
        codegen::boundary::periodic::codegen<T1>(&BP_vars);

        puts("-------- [ codegen : add periodic boundary ]----------");
        const size_t num_colors = periodic_node_color.size();
        codegen::weight::periodic::vars<T1> SUM_P_vars{
            .m                 = m,
            .particle_N        = particl_N,
            .group_size        = 2,
            .threads_per_block = g0.weight_threads,
            .blocks_per_grid   = g0.weight_blocks,
            .doubleTy          = doubleTy,
            .intTy             = intTy,
            .unroll_N          = 1,
            .enable            = has_periodic
        };

        std::size_t total = 1;
        for (size_t i = 0; i < 3; ++i) {
            total *= static_cast<std::size_t>(g0.weight_threads[i]) *
                     static_cast<std::size_t>(g0.weight_blocks[i]);
        }

        auto& threads = g0.periodic_node_color_threads;
        auto& blocks  = g0.periodic_node_color_blocks;
        threads.resize(num_colors);
        blocks.resize(num_colors);

        for (size_t i = 0; i < num_colors; ++i) {
            const auto group_size = periodic_node_color[i].element_size;
            const auto num_groups = (group_size > 0)
                ? (periodic_node_color[i].index_list.size() / group_size)
                : 0u;

            threads[i] = {1u, 1u, 1u};
            blocks[i]  = {1u, 1u, 1u};

            if (num_groups > 0) {
                if (num_groups < total) {
                    unsigned int aligned_threads =
                        static_cast<unsigned int>(std::bit_ceil(num_groups));
                    aligned_threads = std::max<unsigned int>(g0.WARP_N, aligned_threads);
                    aligned_threads = std::min<unsigned int>(g0.max_threads_per_block, aligned_threads);

                    threads[i][0] = aligned_threads;
                    blocks[i][0]  = static_cast<unsigned int>(
                        (num_groups + aligned_threads - 1) / aligned_threads
                    );
                } else {
                    threads[i] = g0.weight_threads;
                    blocks[i]  = g0.weight_blocks;
                }
            }

            SUM_P_vars.threads_per_block = threads[i];
            SUM_P_vars.blocks_per_grid   = blocks[i];
            SUM_P_vars.group_size        = static_cast<myUint>(group_size);
            SUM_P_vars.particle_N        = num_groups;
            SUM_P_vars.enable            = has_periodic && (num_groups > 0);

            codegen::weight::periodic::func SUM_P(
                static_cast<unsigned int>(i), nullptr, SUM_P_vars.enable
            );
            SUM_P_vars.func_name = SUM_P.name();

            if (SUM_P_vars.enable) {
                codegen::weight::periodic::codegen(&SUM_P_vars);
                api::gpu_meta_data(m, SUM_P.name(), SUM_P_vars.threads_per_block);
            }
        }
    }
}

template void codegen_edge<float, spatial_virtual_grid::vGridConfig<float>>(llvm::Module &m, Pic<float> &g0, const spatial_virtual_grid::vGridConfig<float> &config);
template void codegen_edge<double, spatial_virtual_grid::vGridConfig<double>>(llvm::Module &m, Pic<double> &g0, const spatial_virtual_grid::vGridConfig<double> &config);

} // namespace pic
