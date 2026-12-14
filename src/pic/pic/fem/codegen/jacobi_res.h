#ifndef PIC_FEM_PARTS_JACOBI_RES_H
#define PIC_FEM_PARTS_JACOBI_RES_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstddef>
#include <cstdio>

namespace pic::fem::codegen {

template <typename T1>
inline void jacobi_res(llvm::Module &m, const doggo_pipi<T1> &g0, size_t cell_N,
                       llvm::Type *doubleTy, llvm::Type *intTy) {
    puts("-------- [ codegen : fem jacobi residual ] ---------");
    ::codegen::fem::jacobi::residual::func jacobi_res_f;
    ::codegen::fem::jacobi::residual::vars jacobi_res_vars{
        .m                   = m,
        .veritice_dim        = g0.dimension,
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .free_node_N         = g0.free_node_number,
        .threads_per_block   = g0.threads_per_block_fem_jacobi_res,
        .blocks_per_grid     = g0.blocks_per_grid_fem_jacobi_res,
        .unroll_N            = 1,
        .func_name           = jacobi_res_f.name(),
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    ::codegen::fem::jacobi::residual::codegen(&jacobi_res_vars);
    api::gpu_meta_data(m, jacobi_res_f.name(), jacobi_res_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_JACOBI_RES_H
