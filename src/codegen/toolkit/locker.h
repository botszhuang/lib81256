#ifndef TOOLKIT_LOCKER_H
#define TOOLKIT_LOCKER_H

#include "llvm_ir.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include "toolkit/select_type.h"


namespace locker {

   
    inline llvm::Type * select_flag_type(llvm::Module &m, uint64_t count) noexcept {
        return toolkit::select_int_type(m.getContext(), count);
    }

    inline llvm::Type * select_flag_type(llvm::IRBuilder<> &b, uint64_t count) noexcept {
        return toolkit::select_int_type(b.getContext(), count);
    }

    inline void validate_flag_type(llvm::Type *flagTy) {
        
        if (!toolkit::validate_int_type(flagTy)) {
            throw std::runtime_error(
                "locker: flagTy must be i32 or i64 (PTX shared-memory atomic exch only supports 32/64-bit)."
            );
        }

    }

    inline llvm::Type * resolve_flag_type(llvm::Value *shared_flag_ptr, llvm::Type *flagTy = nullptr) {
        if (flagTy != nullptr) {
            validate_flag_type(flagTy);
            return flagTy;
        }
        if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(shared_flag_ptr)) {
            llvm::Type *elemTy = gep->getResultElementType();
            validate_flag_type(elemTy);
            return elemTy;
        }
        throw std::runtime_error(
            "locker: cannot deduce flag type from opaque pointer; pass flagTy explicitly."
        );
    }

    inline auto init_shared_flag(
        llvm::Module &m,
        llvm::IRBuilder<> &b,
        size_t total_threads,
        llvm::Type *flagTy = nullptr
    ) {
        llvm::Type *elemTy = (flagTy != nullptr) ? flagTy : b.getInt64Ty();
        validate_flag_type(elemTy);
        const unsigned byte_width = elemTy->getIntegerBitWidth() / 8;

        auto *sharedArrayTy = llvm::ArrayType::get(elemTy, total_threads);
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
        flag_sharedArray->setAlignment(llvm::Align(byte_width));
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

        auto *elemTy = sharedArrayTy->getElementType();
        validate_flag_type(elemTy);

        auto *raw_tid_x = get_threadId_x(b, gpu);
        auto *tid_x     = b.CreateZExtOrTrunc(raw_tid_x, intTy, "tid_x");
        auto *ZERO_idx  = llvm::ConstantInt::get(intTy, 0);

        return b.CreateInBoundsGEP(
            sharedArrayTy,
            flag_sharedArray,
            {ZERO_idx, tid_x},
            "shared_flag_ptr_i" + std::to_string(elemTy->getIntegerBitWidth())
        );
    }

    inline auto try_claim_element(
        llvm::IRBuilder<> &b,
        llvm::Value * shared_flag_ptr,
        llvm::Value * idx,
        llvm::Type * flagTy = nullptr
    ) {
        llvm::Type *elemTy = resolve_flag_type(shared_flag_ptr, flagTy);
        const unsigned byte_width = elemTy->getIntegerBitWidth() / 8;

        // 使用 (idx + 1) 作為唯一標籤：
        // 1. i64 支援任意索引（含 idx == UINT32_MAX）
        // 2. i32 適用於粒子數小於 UINT32_MAX 的場景，可省下一半 Shared Memory
        auto *idx_cast = b.CreateZExtOrTrunc(idx, elemTy, "idx_flag");
        auto *tag      = b.CreateAdd(idx_cast, llvm::ConstantInt::get(elemTy, 1), "particle_tag");

        auto *old_flag_val = b.CreateAtomicRMW(
            llvm::AtomicRMWInst::Xchg,
            shared_flag_ptr,
            tag,
            llvm::MaybeAlign(byte_width),
            llvm::AtomicOrdering::Monotonic
        );

        return b.CreateICmpNE(old_flag_val, tag, "is_first_for_idx");
    }

    inline void zero_shared_flag(
        llvm::IRBuilder<> &b,
        llvm::Value * shared_flag_ptr,
        llvm::Type * flagTy = nullptr
    ) {
        llvm::Type *elemTy = resolve_flag_type(shared_flag_ptr, flagTy);
        const unsigned byte_width = elemTy->getIntegerBitWidth() / 8;

        auto *current_func = b.GetInsertBlock()->getParent();
        auto *reset_bb = llvm::BasicBlock::Create(b.getContext(), "reset_shared_flag", current_func);
        auto *cont_bb  = llvm::BasicBlock::Create(b.getContext(), "cont_after_reset", current_func);

        GPUArchitecture gpu(b.GetInsertBlock()->getModule()->getTargetTriple().str());
        auto *z_thread_id = get_threadId_z(b, gpu);
        auto *is_z_zero   = b.CreateICmpEQ(z_thread_id, b.getInt32(0), "is_z_zero");
        b.CreateCondBr(is_z_zero, reset_bb, cont_bb);

        b.SetInsertPoint(reset_bb);
        b.CreateStore(llvm::ConstantInt::get(elemTy, 0), shared_flag_ptr)
            ->setAlignment(llvm::Align(byte_width));
        b.CreateBr(cont_bb);

        b.SetInsertPoint(cont_bb);
        create_block_barrier(b);
    }

} // namespace locker

#endif // TOOLKIT_LOCKER_H
