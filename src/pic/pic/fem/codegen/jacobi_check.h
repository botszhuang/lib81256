#ifndef PIC_FEM_PARTS_JACOBI_CHECK_H
#define PIC_FEM_PARTS_JACOBI_CHECK_H

#include "pic/class.h"
#include "api/api.h"
#include "codegen/fem/fem.h"
#include <cstdint>

namespace pic::fem::codegen {

template <typename T1>
inline void jacobi_check(llvm::Module &m, const doggo_pipi<T1> &g0,
                         llvm::Type *doubleTy) {
    ::codegen::fem::jacobi::update_phi::check::func jacobi_check_f;
    ::codegen::fem::jacobi::update_phi::check::vars jacobi_check_vars{
        .m                 = m,
        .node_N            = g0.free_node_number,
        .threads_per_block = g0.threads_per_block_fem_jacobi_check,
        .blocks_per_grid   = g0.blocks_per_grid_fem_jacobi_check,
        .vecter_width      = 1,
        .unroll_N          = 4,
        .func_name         = jacobi_check_f.name(),
        .doubleType        = doubleTy,
        .Wrap_N            = static_cast<int32_t>(g0.WARP_N),
        .Wrap_bytes        = 4,
        .max_res           = static_cast<double>(g0.jacobi_max_res),
        .omega             = static_cast<double>(g0.jacobi_omega)
    };
    ::codegen::fem::jacobi::update_phi::check::codegen(&jacobi_check_vars);
    api::gpu_meta_data(m, jacobi_check_f.name(), jacobi_check_vars.threads_per_block);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_JACOBI_CHECK_H
