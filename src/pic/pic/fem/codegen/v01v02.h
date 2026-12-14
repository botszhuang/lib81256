#ifndef PIC_FEM_PARTS_V01V02_H
#define PIC_FEM_PARTS_V01V02_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstddef>
#include <cstdio>

namespace pic::fem::codegen {

template <typename T1>
inline void V01V02(llvm::Module &m, const doggo_pipi<T1> &g0, size_t cell_N,
                   llvm::Type *doubleTy, llvm::Type *intTy) {
    puts("-------- [ codegen : fem V01V02 ] ---------");
    ::codegen::fem::V01V02::func V01V02_f;
    ::codegen::fem::V01V02::vars V01V02_vars{
        .m                   = m,
        .func_name           = V01V02_f.name(),
        .veritice_N_per_cell = 3,
        .veritice_dim        = g0.dimension,
        .vertices_N          = g0.node_number,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_v01v02,
        .blocks_per_grid     = g0.blocks_per_grid_fem_v01v02,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    ::codegen::fem::V01V02::codegen(&V01V02_vars);
    api::gpu_meta_data(m, V01V02_f.name(), V01V02_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_V01V02_H
