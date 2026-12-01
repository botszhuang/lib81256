#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_REDUCTION_LOOP_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_REDUCTION_LOOP_H

#include "../residual.h"
#include <tuple>

namespace codegen::fem::jacobi::update_phi::detail {

inline auto reduction_loop_builder(
    llvm::IRBuilder<> &b,
    const codegen::loop::func3Ty &kernel_body_func,
    llvm::Value *N_end,
    llvm::Value *start_index,
    llvm::Value *stride,
    llvm::Value *init_acc
) {
    auto &ctx    = b.GetInsertBlock()->getContext();
    auto *func   = b.GetInsertBlock()->getParent();
    auto *L_PRED = b.GetInsertBlock();

    auto *L_COND = llvm::BasicBlock::Create(ctx, "cond", func);
    auto *L_BODY = llvm::BasicBlock::Create(ctx, "body", func);
    auto *L_NEXT = llvm::BasicBlock::Create(ctx, "next", func);

    b.CreateBr(L_COND);
    b.SetInsertPoint(L_COND);
    auto *indexType     = start_index->getType();
    auto *current_index = b.CreatePHI(indexType, 2, "loop_index");
    auto *current_acc   = b.CreatePHI(init_acc->getType(), 2, "loop_acc");

    auto *loop_cond = b.CreateICmpULT(current_index, N_end, "is_valid_loop_index");
    b.CreateCondBr(loop_cond, L_BODY, L_NEXT);

    b.SetInsertPoint(L_BODY);
    auto *acc_from_body    = kernel_body_func(b, current_index, current_acc);
    auto *current_body_end = b.GetInsertBlock();
    auto *updated_index    = b.CreateAdd(current_index, stride, "next_loop_index");
    b.CreateBr(L_COND);

    current_index->addIncoming(start_index, L_PRED);
    current_index->addIncoming(updated_index, current_body_end);

    current_acc->addIncoming(init_acc, L_PRED);
    current_acc->addIncoming(acc_from_body, current_body_end);

    b.SetInsertPoint(L_NEXT);
    return std::make_tuple(current_index, current_acc);
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_REDUCTION_LOOP_H
