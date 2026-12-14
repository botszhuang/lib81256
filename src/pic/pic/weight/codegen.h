#ifndef PIC_WEIGHT_CODEGEN_H
#define PIC_WEIGHT_CODEGEN_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/weight/codegen.h"
#include "codegen/toolkit/locker.h"
#include <cstdio>

namespace pic::weight {

template <typename T1, typename ConfigT>
inline void codegen(
    llvm::Module &m,
    doggo_pipi<T1> &g0,
    const ConfigT &config,
    llvm::Type *doubleTy,
    llvm::Type *intTy
) {
    if (g0.node.empty())         { return; }
    if (g0.node_number == 0)     { return; }
    if (g0.particle_number == 0) { return; }

    const auto particle_N = g0.particle_number;
    puts("-------- [ codegen : rho on nodes ]----------");

    ::codegen::weight::func W;
    ::codegen::weight::vars<T1> W_vars{
        .m                 = m,
        .particle_N        = particle_N,
        .threads_per_block = g0.weight_threads,
        .blocks_per_grid   = g0.weight_blocks,
        .node_N_per_cell   = 3,
        .node_dim          = g0.dimension,
        .doubleTy          = doubleTy,
        .intTy             = intTy,
        .config            = config,
        .func_name         = W.name(),
        .unroll_N          = 1,
        .in_cell_eps       = g0.in_cell_eps,
        .flagTy            = ::locker::select_flag_type(m, particle_N)
    };
    ::codegen::weight::codegen<T1>(&W_vars);
    api::gpu_meta_data(m, W.name(), W_vars.threads_per_block);
}

} // namespace pic::weight

#endif // PIC_WEIGHT_CODEGEN_H
