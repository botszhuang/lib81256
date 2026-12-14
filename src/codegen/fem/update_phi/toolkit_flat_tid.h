#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H

#include "../residual.h"
#include <array>
#include <cstdint>

namespace codegen::fem::jacobi::update_phi::detail {

inline llvm::Value * compute_flat_tid(
    llvm::IRBuilder<> &b,
    GPUArchitecture &gpu,
    llvm::Type *intTy,
    const std::array<uint32_t, 3> &threads_per_block
) {
    auto x_id = get_threadId_x(b, gpu);
    auto tid = ( intTy == x_id->getType() ) ? x_id : b.CreateZExtOrTrunc(x_id, intTy, "tid_x");
    if (threads_per_block[1] > 1) {
        auto y_id = get_threadId_y(b, gpu);
        auto tid_y = ( intTy == y_id->getType() ) ? y_id : b.CreateZExtOrTrunc(y_id, intTy, "tid_y");
        auto bx    = llvm::ConstantInt::get(intTy, threads_per_block[0]);
        auto tidy_bx = b.CreateMul(tid_y, bx, "tidy_bx"); 
        tid = b.CreateAdd(tid, tidy_bx, "tid_xy");
    }
    if (threads_per_block[2] > 1) {
        auto z_id = get_threadId_z(b, gpu);
        auto tid_z = ( intTy == z_id->getType() ) ? z_id : b.CreateZExtOrTrunc(z_id, intTy, "tid_z");
        auto xy_threads = threads_per_block[0] * threads_per_block[1];
        auto bxy   = llvm::ConstantInt::get(intTy, xy_threads);
        auto tidz_bxy = b.CreateMul(tid_z, bxy, "tidz_bxy");
        tid = b.CreateAdd(tid, tidz_bxy, "tid_xyz");
    }
    return tid;
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FLAT_TID_H
