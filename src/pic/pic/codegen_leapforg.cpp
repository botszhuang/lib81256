#include "run.h"

namespace pic {

template <typename T1, typename configClass>
void codegen_leapfrog(
    llvm::Module& m,
    const configClass& g0,
    unsigned int unroll_N
) {
    puts("-------- [ codegen : leapfrog ]----------");
    codegen::leapfrog::X::V0_func V0(nullptr, true);
    codegen::leapfrog::X::func X(nullptr, true);
    codegen::leapfrog::A::func A(nullptr, true);

    { // V0 (0.5 * dt)
        puts("-------- [ codegen : V0 ]----------");
        codegen::leapfrog::X::var<T1> vx {
            .m                 = m,
            .dt                = g0.dt * static_cast<T1>(0.5),
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads,
            .blocks_per_grid   = g0.blocks,
            .unroll_N          = unroll_N,
            .func_name         = V0.name()
        };
        codegen::leapfrog::X::codegen(vx);
    }

    { // X and V (full dt)
        puts("-------- [ codegen : X and V ]----------");
        codegen::leapfrog::X::var<T1> vx {
            .m                 = m,
            .dt                = g0.dt,
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads,
            .blocks_per_grid   = g0.blocks,
            .unroll_N          = unroll_N,
            .func_name         = X.name()
        };
        codegen::leapfrog::X::codegen(vx);
    }

    { // A
        puts("-------- [ codegen : A ]----------");
        codegen::leapfrog::A::var<T1> va {
            .m                 = m,
            .dt                = g0.dt,
            .veritice_dim      = g0.dimension,
            .particle_N        = g0.particle_number,
            .threads_per_block = g0.threads,
            .blocks_per_grid   = g0.blocks,
            .unroll_N          = 1,
            .func_name         = A.name()
        };
        codegen::leapfrog::A::codegen(va);
    }

    api::gpu_meta_data(m, V0.name(), g0.threads);
    api::gpu_meta_data(m, X.name(),  g0.threads);
    api::gpu_meta_data(m, A.name(),  g0.threads);
}

template void codegen_leapfrog<double, ::Pic<double>>(llvm::Module&, const ::Pic<double>&, unsigned int);
template void codegen_leapfrog<float, ::Pic<float>>(llvm::Module&, const ::Pic<float>&, unsigned int);

} // namespace pic
