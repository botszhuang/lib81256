#ifndef PIC_FEM_PARTS_E_FIELD_H
#define PIC_FEM_PARTS_E_FIELD_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstddef>
#include <cstdio>

namespace pic::fem::codegen {

template <typename T1>
inline void e_field(llvm::Module &m, const doggo_pipi<T1> &g0, size_t cell_N,
                    llvm::Type *doubleTy, llvm::Type *intTy) {
    puts("-------- [ codegen : fem E ] ---------");
    ::codegen::fem::E::func E_f;
    ::codegen::fem::E::vars E_vars{
        .m                   = m,
        .func_name           = E_f.name(),
        .veritice_N_per_cell = 3,
        .veritice_dim        = g0.dimension,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_E,
        .blocks_per_grid     = g0.blocks_per_grid_fem_E,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    ::codegen::fem::E::codegen(&E_vars);
    api::gpu_meta_data(m, E_f.name(), E_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_E_FIELD_H
