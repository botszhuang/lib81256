#include "run.h"

namespace pic::acc {

template <typename T1>
void codegen_const_q_mass(
    llvm::Module &m,
    doggo_pipi<T1> &g0,
    const spatial_virtual_grid::vGridConfig<T1> &config
) {
    puts("-------- [ codegen : accelerate (const_q_mass) ] ---------");
    const auto intTy = mapToLLVMtype(size_t(0), m.getContext());

    ::codegen::accelerate::const_q_mass::func A;
    ::codegen::accelerate::const_q_mass::var<T1> A_vars{
        .m                 = m,
        .dt                = g0.dt,
        .dim               = g0.dimension,
        .particle_N        = g0.particle_number,
        .threads_per_block = g0.threads_per_block_acc,
        .blocks_per_grid   = g0.blocks_per_grid_acc,
        .intTy             = intTy,
        .config            = config,
        .unroll_N          = 1,
        .func_name         = A.name(),
        .in_cell_eps       = g0.in_cell_eps,
        .flagTy            = ::locker::select_flag_type(m, g0.particle_number)
    };
    ::codegen::accelerate::const_q_mass::codegen(A_vars);
    api::gpu_meta_data(m, A.name(), A_vars.threads_per_block);
}

template void codegen_const_q_mass<float>(llvm::Module &m, doggo_pipi<float> &g0, const spatial_virtual_grid::vGridConfig<float> &config);
template void codegen_const_q_mass<double>(llvm::Module &m, doggo_pipi<double> &g0, const spatial_virtual_grid::vGridConfig<double> &config);

} // namespace pic::acc
