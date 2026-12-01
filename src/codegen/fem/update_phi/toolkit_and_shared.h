#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_AND_SHARED_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_AND_SHARED_H

#include "../residual.h"
#include <cstdint>

namespace codegen::fem::jacobi::update_phi::detail {

inline llvm::Value * and_by_shared_memory(
    llvm::IRBuilder<> &b,
    llvm::Value *tid,
    llvm::Value *shared_stop_ptr,
    llvm::Value *stop_i1_from_loop,
    llvm::Type *i32Type,
    uint32_t threads_per_block_scal
) {
    auto *stop_i32      = b.CreateZExt(stop_i1_from_loop, i32Type, "stop_i32");
    auto *my_shared_ptr = b.CreateGEP(i32Type, shared_stop_ptr, tid, "my_shared_ptr");
    b.CreateStore(stop_i32, my_shared_ptr);

    create_block_barrier(b);

    auto *zero = llvm::ConstantInt::get(i32Type, 0);
    for (uint32_t sid = (threads_per_block_scal >> 1); sid > 0; sid >>= 1) {
        auto *sid_val        = llvm::ConstantInt::get(i32Type, sid);
        auto *is_active      = b.CreateICmpULT(tid, sid_val, "is_active");
        auto *guest_idx      = b.CreateAdd(tid, sid_val, "guest_idx");
        auto *safe_guest_idx = b.CreateSelect(is_active, guest_idx, zero, "safe_idx");

        auto *guest_ptr = b.CreateGEP(i32Type, shared_stop_ptr, safe_guest_idx);
        auto *host_ptr  = b.CreateGEP(i32Type, shared_stop_ptr, tid);

        auto *guest_val = b.CreateLoad(i32Type, guest_ptr, "guest_val");
        auto *host_val  = b.CreateLoad(i32Type, host_ptr, "host_val");

        auto *and_val = b.CreateAnd(host_val, guest_val, "and_val");
        auto *new_val = b.CreateSelect(is_active, and_val, host_val, "new_val");

        b.CreateStore(new_val, host_ptr);
        create_block_barrier(b);
    }

    return b.CreateLoad(
        i32Type,
        b.CreateGEP(i32Type, shared_stop_ptr, zero),
        "final_block_reduction"
    );
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_AND_SHARED_H
