#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H

#include "../residual.h"
#include <array>
#include <cstdint>

namespace codegen::fem::jacobi::update_phi::detail {

inline llvm::Value * compute_flat_tid(
    llvm::IRBuilder<> &b,
    GPUArchitecture &gpu,
    llvm::Type *i32Ty,
    const std::array<uint32_t, 3> &threads_per_block
) {
    auto tid = b.CreateZExtOrTrunc(get_threadId_x(b, gpu), i32Ty, "tid_x");
    if (threads_per_block[1] > 1) {
        auto tid_y = b.CreateZExtOrTrunc(get_threadId_y(b, gpu), i32Ty, "tid_y");
        auto bx    = llvm::ConstantInt::get(i32Ty, threads_per_block[0]);
        tid = b.CreateAdd(tid, b.CreateMul(tid_y, bx), "tid_xy");
    }
    if (threads_per_block[2] > 1) {
        auto tid_z = b.CreateZExtOrTrunc(get_threadId_z(b, gpu), i32Ty, "tid_z");
        auto bxy   = llvm::ConstantInt::get(i32Ty, threads_per_block[0] * threads_per_block[1]);
        tid = b.CreateAdd(tid, b.CreateMul(tid_z, bxy), "tid_xyz");
    }
    return tid;
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H
