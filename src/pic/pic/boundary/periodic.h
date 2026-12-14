#ifndef PIC_EDGE_CODEGEN_PERIODIC_H
#define PIC_EDGE_CODEGEN_PERIODIC_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/boundary/init.h"
#include "codegen/toolkit/locker.h"
#include <cstdio>

namespace pic::boundary::codegen {

template <typename T1, typename ConfigT>
inline void periodic(
    llvm::Module &m,
    doggo_pipi<T1> &g0,
    const ConfigT &config,
    llvm::Type *doubleTy,
    llvm::Type *intTy
) {
    const bool has_periodic = !g0.periodic_edge_node_list.empty();
    if (!has_periodic) {
        return;
    }

    const auto particle_N = g0.particle_number;
    puts("-------- [ codegen : periodic boundary (BP0 / BP1) ]----------");

    ::codegen::boundary::periodic::func BP0(nullptr, has_periodic);
    ::codegen::boundary::periodic::func BP1(nullptr, has_periodic, "boundary_periodic_1");

    ::codegen::boundary::vars<T1> BP_vars{
        .m                   = m,
        .particle_N          = particle_N,
        .threads_per_block   = g0.periodic_boundary0_threads,
        .blocks_per_grid     = g0.periodic_boundary0_blocks,
        .dim                 = g0.dimension,
        .doubleTy            = doubleTy,
        .intTy               = intTy,
        .config              = config,
        .edge_hash_table_max = g0.periodic_edge_hash.table.size(),
        .label               = ::codegen::boundary::LABEL::periodic_init,
        .func_name           = BP0.name(),
        .unroll_N            = 1,
        .enable              = has_periodic,
        .flagTy              = ::locker::select_flag_type(m, particle_N)
    };
    ::codegen::boundary::periodic::codegen<T1>(&BP_vars);

    BP_vars.threads_per_block = g0.periodic_boundary1_threads;
    BP_vars.blocks_per_grid   = g0.periodic_boundary1_blocks;
    BP_vars.label             = ::codegen::boundary::LABEL::periodic_second;
    BP_vars.func_name         = BP1.name();
    ::codegen::boundary::periodic::codegen<T1>(&BP_vars);
}

} // namespace pic::boundary::codegen

#endif // PIC_EDGE_CODEGEN_PERIODIC_H
