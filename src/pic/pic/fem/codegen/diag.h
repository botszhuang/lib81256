#ifndef PIC_FEM_PARTS_DIAG_H
#define PIC_FEM_PARTS_DIAG_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstddef>
#include <cstdio>

namespace pic::fem::codegen {

template <typename T1>
inline void diag(llvm::Module &m, const doggo_pipi<T1> &g0, size_t cell_N,
                 llvm::Type *doubleTy, llvm::Type *intTy) {
    puts("-------- [ codegen : fem diag ] ---------");
    ::codegen::fem::diag::func diag_f;
    ::codegen::fem::diag::vars diag_vars{
        .m                   = m,
        .func_name           = diag_f.name(),
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_diag,
        .blocks_per_grid     = g0.blocks_per_grid_fem_diag,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    ::codegen::fem::diag::codegen(&diag_vars);
    api::gpu_meta_data(m, diag_f.name(), diag_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_DIAG_H
