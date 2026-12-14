#ifndef CODEGEN_LOOP_UNROLL_H
#define CODEGEN_LOOP_UNROLL_H

#include <array>
#include "llvm_ir.h"
#include "type_macro.h"

namespace codegen::loop {
 
    using func2Ty = std::function<void(llvm::IRBuilder<>&, llvm::Value*)>;
    using func3Ty = std::function<llvm::Value*(llvm::IRBuilder<>&, llvm::Value*, llvm::Value*)>;

    inline func2Ty unroll_func(
        llvm::Value * stride,
        llvm::Type * indexType,
        myUint unroll_N,
        func2Ty body
    ) {
        if (unroll_N <= 1) {
            return body;
        }
        return [stride, indexType, unroll_N, body = std::move(body)](
            llvm::IRBuilder<> &b,
            llvm::Value *base_idx
        ) {
            llvm::Type *idx_ty = (indexType != nullptr) ? indexType : base_idx->getType();
            
            llvm::Value *base_val = (base_idx->getType() == idx_ty)
                ? base_idx
                : b.CreateZExtOrTrunc(base_idx, idx_ty, "unroll_base");

            llvm::Value *step_val = (stride->getType() == idx_ty)
                ? stride
                : b.CreateZExtOrTrunc(stride, idx_ty, "unroll_stride");

            body(b, base_val);
            for (myUint u = 1; u < unroll_N; ++u) {
                auto *u_val    = llvm::ConstantInt::get(idx_ty, static_cast<uint64_t>(u));
                auto *offset   = b.CreateMul(step_val, u_val, "unroll_offset");
                auto *curr_idx = b.CreateAdd(base_val, offset, "unroll_idx");
                body(b, curr_idx);
            }
        };
    }

    inline func3Ty unroll_func(
        llvm::Value * stride,
        llvm::Type * indexType,
        myUint unroll_N,
        func3Ty body
    ) {
        if (unroll_N <= 1) {
            return body;
        }
        return [stride, indexType, unroll_N, body = std::move(body)](
            llvm::IRBuilder<> &b,
            llvm::Value *base_idx,
            llvm::Value *acc
        ) -> llvm::Value * {
            llvm::Type *idx_ty = (indexType != nullptr) ? indexType : base_idx->getType();
            llvm::Value *base_val = (base_idx->getType() == idx_ty)
                ? base_idx
                : b.CreateZExtOrTrunc(base_idx, idx_ty, "unroll_base");
            llvm::Value *step_val = (stride->getType() == idx_ty)
                ? stride
                : b.CreateZExtOrTrunc(stride, idx_ty, "unroll_stride");

            llvm::Value *curr_acc = body(b, base_val, acc);
            for (myUint u = 1; u < unroll_N; ++u) {
                auto *u_val    = llvm::ConstantInt::get(idx_ty, static_cast<uint64_t>(u));
                auto *offset   = b.CreateMul(step_val, u_val, "unroll_offset");
                auto *curr_idx = b.CreateAdd(base_val, offset, "unroll_idx");
                curr_acc       = body(b, curr_idx, curr_acc);
            }
            return curr_acc;
        };
    }

} // namespace codegen::loop

#endif // CODEGEN_LOOP_UNROLL_H
