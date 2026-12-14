#ifndef PIC_EDGE_CODEGEN_REBOUNCE_H
#define PIC_EDGE_CODEGEN_REBOUNCE_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/boundary/init.h"
#include "codegen/toolkit/locker.h"
#include <cstdio>

namespace pic::boundary::codegen {

template <typename T1, typename ConfigT>
inline void rebounce(
    llvm::Module &m,
    doggo_pipi<T1> &g0,
    const ConfigT &config,
    llvm::Type *doubleTy,
    llvm::Type *intTy
) {
    const bool has_rebounce = !g0.rebounce_edge_node_list.empty();
    if (!has_rebounce) {
        return;
    }

    const auto particle_N = g0.particle_number;
    puts("-------- [ codegen : wall (BW0 / BW1) ]--------------");

    ::codegen::boundary::rebounce::func BW0(nullptr, has_rebounce);
    ::codegen::boundary::rebounce::func BW1(nullptr, has_rebounce, "boundary_rebounce_1");

    ::codegen::boundary::vars<T1> BW_vars{
        .m                   = m,
        .particle_N          = particle_N,
        .threads_per_block   = g0.rebounce_boundary0_threads,
        .blocks_per_grid     = g0.rebounce_boundary0_blocks,
        .dim                 = g0.dimension,
        .doubleTy            = doubleTy,
        .intTy               = intTy,
        .config              = config,
        .edge_hash_table_max = g0.rebounce_edge_hash.table.size(),
        .label               = ::codegen::boundary::LABEL::rebounce_init,
        .func_name           = BW0.name(),
        .unroll_N            = 1,
        .enable              = has_rebounce,
        .flagTy              = ::locker::select_flag_type(m, particle_N)
    };
    ::codegen::boundary::rebounce::codegen<T1>(&BW_vars);

    BW_vars.threads_per_block = g0.rebounce_boundary1_threads;
    BW_vars.blocks_per_grid   = g0.rebounce_boundary1_blocks;
    BW_vars.label             = ::codegen::boundary::LABEL::rebounce_second;
    BW_vars.func_name         = BW1.name();
    ::codegen::boundary::rebounce::codegen<T1>(&BW_vars);
}

} // namespace pic::boundary::codegen

#endif // PIC_EDGE_CODEGEN_REBOUNCE_H
