#include "run.h"

namespace pic::leapfrog {

template <typename T1, typename configClass>
void codegen(
    llvm::Module& m,
    const configClass& g0,
    unsigned int unroll_N
) {
    puts("-------- [ codegen : leapfrog ]----------");
    ::codegen::leapfrog::X::V0_func V0(nullptr, true);
    ::codegen::leapfrog::X::func X(nullptr, true);

    { // V0 (0.5 * dt)
        puts("-------- [ codegen : V0 ]----------");
        ::codegen::leapfrog::X::var<T1> vx {
            .m                 = m,
            .dt                = g0.dt * static_cast<T1>(0.5),
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads_per_block_leapfrog,
            .blocks_per_grid   = g0.blocks_per_grid_leapfrog,
            .unroll_N          = unroll_N,
            .func_name         = V0.name()
        };
        ::codegen::leapfrog::X::codegen(vx);
    }

    { // X and V (full dt)
        puts("-------- [ codegen : X and V ]----------");
        ::codegen::leapfrog::X::var<T1> vx {
            .m                 = m,
            .dt                = g0.dt,
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads_per_block_leapfrog,
            .blocks_per_grid   = g0.blocks_per_grid_leapfrog,
            .unroll_N          = unroll_N,
            .func_name         = X.name()
        };
        ::codegen::leapfrog::X::codegen(vx);
    }

    api::gpu_meta_data(m, V0.name(), g0.threads_per_block_leapfrog);
    api::gpu_meta_data(m, X.name(),  g0.threads_per_block_leapfrog);

    // 僅在非 const_q_mass 模式下生成 1D 簡諧運動 A_func，使用專屬的 acc threads & blocks
    if (g0.accelerate_type != "const_q_mass") {
        puts("-------- [ codegen : A (1D) ]----------");
        ::codegen::leapfrog::A::func A(nullptr, true);
        ::codegen::leapfrog::A::var<T1> va {
            .m                 = m,
            .dt                = g0.dt,
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads_per_block_acc,
            .blocks_per_grid   = g0.blocks_per_grid_acc,
            .unroll_N          = 1,
            .func_name         = A.name()
        };
        ::codegen::leapfrog::A::codegen(va);
        api::gpu_meta_data(m, A.name(), g0.threads_per_block_acc);
    }
}

template void codegen<double, ::doggo_pipi<double>>(llvm::Module&, const ::doggo_pipi<double>&, unsigned int);
template void codegen<float, ::doggo_pipi<float>>(llvm::Module&, const ::doggo_pipi<float>&, unsigned int);

} // namespace pic::leapfrog
