#ifndef PIC_FEM_PARTS_JACOBI_STEP_H
#define PIC_FEM_PARTS_JACOBI_STEP_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"

namespace pic::fem::codegen {

template <typename T1>
inline void jacobi_step(llvm::Module &m, const doggo_pipi<T1> &g0,
                        llvm::Type *doubleTy) {
    ::codegen::fem::jacobi::update_phi::step::func jacobi_step_f;
    ::codegen::fem::jacobi::update_phi::step::vars jacobi_step_vars{
        .m                 = m,
        .node_N            = g0.free_node_number,
        .threads_per_block = g0.threads_per_block_fem_jacobi_step,
        .blocks_per_grid   = g0.blocks_per_grid_fem_jacobi_step,
        .vecter_width      = 1,
        .unroll_N          = 4,
        .func_name         = jacobi_step_f.name(),
        .doubleType        = doubleTy,
        .omega             = static_cast<double>(g0.jacobi_omega)
    };
    ::codegen::fem::jacobi::update_phi::step::codegen(&jacobi_step_vars);
    api::gpu_meta_data(m, jacobi_step_f.name(), jacobi_step_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_JACOBI_STEP_H
