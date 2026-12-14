#include "run.h"

namespace pic::subtract_Q0 {

template <typename T1, typename configClass>
void codegen(
    llvm::Module& m,
    const configClass& g0,
    unsigned int unroll_N
) {
    puts("-------- [ codegen : subtract_Q0 ]----------");
    auto *doubleTy = mapToLLVMtype(T1(0), m.getContext());

    ::codegen::subtract_Q0::func f0(nullptr, true);
    ::codegen::subtract_Q0::var<T1> vx {
        .m                 = m,
        .node_N            = g0.node_number,
        .doubleTy          = doubleTy,
        .threads_per_block = g0.threads_per_block_Q0,
        .blocks_per_grid   = g0.blocks_per_grid_Q0,
        .unroll_N          = unroll_N,
        .func_name         = f0.name()
    };
    ::codegen::subtract_Q0::codegen(vx);

    api::gpu_meta_data(m, f0.name(), vx.threads_per_block);
}

template void codegen<double, ::doggo_pipi<double>>(llvm::Module&, const ::doggo_pipi<double>&, unsigned int);
template void codegen<float, ::doggo_pipi<float>>(llvm::Module&, const ::doggo_pipi<float>&, unsigned int);

} // namespace pic::subtract_Q0
