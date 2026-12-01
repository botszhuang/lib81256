#pragma once
#include "llvm_ir.h"

namespace codegen::vector {

    inline llvm::Value* dot_product ( llvm::IRBuilder<>& b, llvm::Value* A, llvm::Value* B ){
        auto zero = llvm::ConstantFP::get(A->getType()->getScalarType(), 0.0);
        auto AB = b.CreateFMul(A, B, "v_n_mul");
        auto v_dot = b.CreateFAddReduce(zero, AB);
        return v_dot;
    }

    // 2D Cross Product: (A_x * B_y - A_y * B_x)
    inline llvm::Value* cross_product_2D (llvm::IRBuilder<>& b, llvm::Value* A, llvm::Value* B) {
        auto A_x = b.CreateExtractElement(A, uint64_t(0));
        auto A_y = b.CreateExtractElement(A, uint64_t(1));
        auto B_x = b.CreateExtractElement(B, uint64_t(0));
        auto B_y = b.CreateExtractElement(B, uint64_t(1));
        auto Ax_By = b.CreateFMul(A_x, B_y);
        auto Ay_Bx = b.CreateFMul(A_y, B_x);
        return b.CreateFSub(Ax_By, Ay_Bx, "cross");
    }

} // namespace codegen::vector


