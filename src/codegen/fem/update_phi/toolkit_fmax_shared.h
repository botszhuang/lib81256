#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FMAX_SHARED_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FMAX_SHARED_H

#include "../residual.h"
#include <cstdint>

namespace codegen::fem::jacobi::update_phi::detail {

inline llvm::Value * fmax_by_shared_memory(
    llvm::IRBuilder<> &b,
    llvm::Value *tid,
    llvm::Value *shared_max_ptr,
    llvm::Value *local_max_fp,
    llvm::Type *fpType,
    llvm::Type *i32Type,
    uint32_t threads_per_block_scal
) {
    auto *m        = b.GetInsertBlock()->getModule();
    auto *max_func = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::maxnum, {fpType});

    auto *my_shared_ptr = b.CreateGEP(fpType, shared_max_ptr, tid, "my_shared_max_ptr");
    b.CreateStore(local_max_fp, my_shared_ptr);

    create_block_barrier(b);

    auto *zero = llvm::ConstantInt::get(i32Type, 0);
    for (uint32_t sid = (threads_per_block_scal >> 1); sid > 0; sid >>= 1) {
        auto *sid_val        = llvm::ConstantInt::get(i32Type, sid);
        auto *is_active      = b.CreateICmpULT(tid, sid_val, "is_active_max");
        auto *guest_idx      = b.CreateAdd(tid, sid_val, "guest_max_idx");
        auto *safe_guest_idx = b.CreateSelect(is_active, guest_idx, zero, "safe_max_idx");

        auto *guest_ptr = b.CreateGEP(fpType, shared_max_ptr, safe_guest_idx);
        auto *host_ptr  = b.CreateGEP(fpType, shared_max_ptr, tid);

        auto *guest_val = b.CreateLoad(fpType, guest_ptr, "guest_max_val");
        auto *host_val  = b.CreateLoad(fpType, host_ptr, "host_max_val");

        auto *max_val = b.CreateCall(max_func, {host_val, guest_val}, "fmax_val");
        auto *new_val = b.CreateSelect(is_active, max_val, host_val, "new_max_val");

        b.CreateStore(new_val, host_ptr);
        create_block_barrier(b);
    }

    return b.CreateLoad(
        fpType,
        b.CreateGEP(fpType, shared_max_ptr, zero),
        "final_block_fmax"
    );
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_FMAX_SHARED_H
