#ifndef TOOLKIT_LOCKER_H
#define TOOLKIT_LOCKER_H

#include "llvm_ir.h"
#include <tuple>

namespace locker {
    #define flagPtrTYPE(b) (b.getInt64Ty())
    #define flagPtrByte (8)

    inline auto init_shared_flag(llvm::Module &m, llvm::IRBuilder<> &b, size_t total_threads) {
        auto *sharedArrayTy = llvm::ArrayType::get(flagPtrTYPE(b), total_threads);
        // PTX .shared 變數禁止帶初始值，必須使用 UndefValue
        auto *flag_sharedArray = new llvm::GlobalVariable(
            m,
            sharedArrayTy,
            false,
            llvm::GlobalValue::InternalLinkage,
            llvm::UndefValue::get(sharedArrayTy),
            "flag_sharedArray",
            nullptr,
            llvm::GlobalValue::NotThreadLocal,
            shared_memory_llvm_index // 3 (.shared)
        );
        flag_sharedArray->setAlignment(llvm::Align(flagPtrByte));
        return std::make_tuple(flag_sharedArray, sharedArrayTy);
    }

    inline auto thread_private_slot_ptr(
        llvm::IRBuilder<> &b,
        llvm::Value * flag_sharedArray,
        llvm::ArrayType * sharedArrayTy,
        llvm::Type * intTy
    ) {
        auto *m = b.GetInsertBlock()->getModule();
        GPUArchitecture gpu(m->getTargetTriple().str());

        auto *raw_tid_x = get_threadId_x(b, gpu);
        auto *tid_x     = b.CreateZExtOrTrunc(raw_tid_x, intTy, "tid_x");
        auto *ZERO_idx  = llvm::ConstantInt::get(intTy, 0);

        return b.CreateInBoundsGEP(
            sharedArrayTy,
            flag_sharedArray,
            {ZERO_idx, tid_x},
            "shared_flag_ptr_i64"
        );
    }

    inline auto try_claim_element(
        llvm::IRBuilder<> &b,
        llvm::Value * shared_flag_ptr,
        llvm::Value * idx
    ) {
        // 使用 64-bit (idx + 1) 作為唯一標籤：
        // 1. 永遠大於等於 1，不會與 zero_shared_flag 初始化的 0 碰撞（含 idx == UINT32_MAX）
        // 2. Grid-Stride Loop 中 idx 嚴格遞增，跨迭代標籤絕不重複，每輪僅需一次尾端同步即可
        auto *idx_i64 = b.CreateZExtOrTrunc(idx, flagPtrTYPE(b), "idx_i64");
        auto *tag_i64 = b.CreateAdd(idx_i64, llvm::ConstantInt::get(flagPtrTYPE(b), 1), "particle_tag");

        auto *old_flag_val = b.CreateAtomicRMW(
            llvm::AtomicRMWInst::Xchg,
            shared_flag_ptr,
            tag_i64,
            llvm::MaybeAlign(flagPtrByte),
            llvm::AtomicOrdering::Monotonic
        );

        return b.CreateICmpNE(old_flag_val, tag_i64, "is_first_for_idx");
    }

    inline void zero_shared_flag(
        llvm::IRBuilder<> &b,
        llvm::Value * shared_flag_ptr
    ) {
        auto *current_func = b.GetInsertBlock()->getParent();
        auto *reset_bb = llvm::BasicBlock::Create(b.getContext(), "reset_shared_flag", current_func);
        auto *cont_bb  = llvm::BasicBlock::Create(b.getContext(), "cont_after_reset", current_func);

        GPUArchitecture gpu(b.GetInsertBlock()->getModule()->getTargetTriple().str());
        auto *z_thread_id = get_threadId_z(b, gpu);
        auto *is_z_zero   = b.CreateICmpEQ(z_thread_id, b.getInt32(0), "is_z_zero");
        b.CreateCondBr(is_z_zero, reset_bb, cont_bb);

        b.SetInsertPoint(reset_bb);
        b.CreateStore(llvm::ConstantInt::get(flagPtrTYPE(b), 0), shared_flag_ptr)
            ->setAlignment(llvm::Align(flagPtrByte));
        b.CreateBr(cont_bb);

        b.SetInsertPoint(cont_bb);
        create_block_barrier(b);
    }

    #undef flagPtrTYPE
    #undef flagPtrByte
} // namespace locker

#endif // TOOLKIT_LOCKER_H
