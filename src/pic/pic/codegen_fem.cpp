#include "run.h"
#include <array>
#include <tuple>

namespace pic {

template <typename T1>
void codegen_fem(llvm::Module &m, Pic<T1> &g0) {

    const size_t cell_N = g0.triangle_nodes.size() / 3;
    const auto doubleTy = mapToLLVMtype(T1(0), m.getContext());
    const auto intTy    = mapToLLVMtype(size_t(0), m.getContext());

    puts("-------- [ codegen : fem local stiffness matrix ] ---------");
    codegen::fem::local_stiffness_matrix::func LSM;
    codegen::fem::local_stiffness_matrix::vars LSM_vars{
        .m                   = m,
        .func_name           = LSM.name(),
        .veritice_dim        = g0.dimension,
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_cell_N,
        .blocks_per_grid     = g0.blocks_per_grid_fem_cell_N,
        .doubleTy            = doubleTy,
        .intTy               = intTy,
        .batch_size          = 4
    };
    codegen::fem::local_stiffness_matrix::codegen(&LSM_vars);
    api::gpu_meta_data(m, LSM.name(), LSM_vars.threads_per_block);

    puts("-------- [ codegen : fem diag ] ---------");
    codegen::fem::diag::func diag;
    codegen::fem::diag::vars diag_vars{
        .m                   = m,
        .func_name           = diag.name(),
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_cell_N,
        .blocks_per_grid     = g0.blocks_per_grid_fem_cell_N,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    codegen::fem::diag::codegen(&diag_vars);
    api::gpu_meta_data(m, diag.name(), diag_vars.threads_per_block);

    puts("-------- [ codegen : fem jacobi residual ] ---------");
    codegen::fem::jacobi::residual::func jacobi_res;
    codegen::fem::jacobi::residual::vars jacobi_res_vars{
        .m                   = m,
        .veritice_dim        = g0.dimension,
        .veritice_N_per_cell = 3,
        .cell_N              = cell_N,
        .free_node_N         = g0.free_node_number,
        .threads_per_block   = g0.threads_per_block_fem_cell_N,
        .blocks_per_grid     = g0.blocks_per_grid_fem_cell_N,
        .unroll_N            = 1,
        .func_name           = jacobi_res.name(),
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    codegen::fem::jacobi::residual::codegen(&jacobi_res_vars);
    api::gpu_meta_data(m, jacobi_res.name(), jacobi_res_vars.threads_per_block);

    puts("-------- [ codegen : fem E ] ---------");
    codegen::fem::E::func E_f;
    codegen::fem::E::vars E_vars{
        .m                   = m,
        .func_name           = E_f.name(),
        .veritice_N_per_cell = 3,
        .veritice_dim        = g0.dimension,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_cell_N,
        .blocks_per_grid     = g0.blocks_per_grid_fem_cell_N,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    codegen::fem::E::codegen(&E_vars);
    api::gpu_meta_data(m, E_f.name(), E_vars.threads_per_block);

    puts("-------- [ codegen : fem jacobi update_phi (scale / step / check) ] ---------");
    codegen::fem::jacobi::update_phi::scale::func jacobi_scale;
    codegen::fem::jacobi::update_phi::scale::vars jacobi_scale_vars{
        .m                 = m,
        .node_N            = g0.free_node_number,
        .threads_per_block = g0.threads_per_block_node_N,
        .blocks_per_grid   = g0.blocks_per_grid_node_N,
        .func_name         = jacobi_scale.name(),
        .doubleType        = doubleTy
    };
    codegen::fem::jacobi::update_phi::scale::codegen(&jacobi_scale_vars);
    api::gpu_meta_data(m, jacobi_scale.name(), jacobi_scale_vars.threads_per_block);

    codegen::fem::jacobi::update_phi::step::func jacobi_step;
    codegen::fem::jacobi::update_phi::step::vars jacobi_step_vars{
        .m                 = m,
        .node_N            = g0.free_node_number,
        .threads_per_block = g0.threads_per_block_node_N,
        .blocks_per_grid   = g0.blocks_per_grid_node_N,
        .vecter_width      = 1,
        .unroll_N          = 4,
        .func_name         = jacobi_step.name(),
        .doubleType        = doubleTy
    };
    codegen::fem::jacobi::update_phi::step::codegen(&jacobi_step_vars);
    api::gpu_meta_data(m, jacobi_step.name(), jacobi_step_vars.threads_per_block);

    codegen::fem::jacobi::update_phi::check::func jacobi_check;
    codegen::fem::jacobi::update_phi::check::vars jacobi_check_vars{
        .m                 = m,
        .node_N            = g0.free_node_number,
        .threads_per_block = g0.threads_per_block_node_N,
        .blocks_per_grid   = g0.blocks_per_grid_node_N,
        .vecter_width      = 1,
        .unroll_N          = 4,
        .func_name         = jacobi_check.name(),
        .doubleType        = doubleTy,
        .Wrap_N            = static_cast<int32_t>(g0.WARP_N),
        .Wrap_bytes        = 4,
        .rtol              = static_cast<double>(g0.jacobi_rtol),
        .atol              = static_cast<double>(g0.jacobi_atol)
    };
    codegen::fem::jacobi::update_phi::check::codegen(&jacobi_check_vars);
    api::gpu_meta_data(m, jacobi_check.name(), jacobi_check_vars.threads_per_block);

    puts("-------- [ codegen : fem E_init ] ---------");
    codegen::fem::E::init::func E_init_f;
    codegen::fem::E::init::vars E_init_vars{
        .m                   = m,
        .func_name           = E_init_f.name(),
        .veritice_N_per_cell = 3,
        .veritice_dim        = g0.dimension,
        .vertices_N          = g0.node_number,
        .cell_N              = cell_N,
        .unroll_N            = 1,
        .threads_per_block   = g0.threads_per_block_fem_cell_N,
        .blocks_per_grid     = g0.blocks_per_grid_fem_cell_N,
        .doubleType          = doubleTy,
        .verticesIdType      = intTy
    };
    codegen::fem::E::init::codegen(&E_init_vars);
    api::gpu_meta_data(m, E_init_f.name(), E_init_vars.threads_per_block);
}

template void codegen_fem(llvm::Module &m, Pic<float> &g0);
template void codegen_fem(llvm::Module &m, Pic<double> &g0);

} // namespace pic
