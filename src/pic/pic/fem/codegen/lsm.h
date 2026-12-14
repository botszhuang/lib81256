#ifndef PIC_FEM_PARTS_LSM_H
#define PIC_FEM_PARTS_LSM_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstddef>
#include <cstdio>

namespace pic::fem::codegen {

template <typename T1>
inline void lsm(llvm::Module &m, const doggo_pipi<T1> &g0, size_t cell_N,
                llvm::Type *doubleTy, llvm::Type *intTy) {
    puts("-------- [ codegen : fem local stiffness matrix ] ---------");
    ::codegen::fem::local_stiffness_matrix::func LSM;
    ::codegen::fem::local_stiffness_matrix::vars LSM_vars{
        .m                   = m,
        .func_name           = LSM.name(),
        .veritice_dim        = g0.dimension,
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_lsm,
        .blocks_per_grid     = g0.blocks_per_grid_fem_lsm,
        .doubleTy            = doubleTy,
        .intTy               = intTy,
        .batch_size          = 4
    };
    ::codegen::fem::local_stiffness_matrix::codegen(&LSM_vars);
    api::gpu_meta_data(m, LSM.name(), LSM_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_LSM_H
