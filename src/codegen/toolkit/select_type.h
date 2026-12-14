#ifndef TOOLKIT_SELECT_TYPE_H
#define TOOLKIT_SELECT_TYPE_H

#include "llvm_ir.h"
#include <algorithm>
#include <cstdint>
#include <llvm/IR/Type.h>

namespace toolkit {

    inline constexpr unsigned int EIGHT      = 8;
    inline constexpr unsigned int SIXTEEN    = 16;
    inline constexpr unsigned int THIRTY_TWO = 32;
    inline constexpr unsigned int SIXTY_FOUR = 64;

    inline llvm::Type * select_int_type_range(
        llvm::LLVMContext &ctx,
        uint64_t count,
        unsigned int min_bits = THIRTY_TWO,
        unsigned int max_bits = SIXTY_FOUR
    ) noexcept {
        const unsigned int safe_min = std::max(EIGHT, min_bits);
        const unsigned int safe_max = std::max(safe_min, std::min(SIXTY_FOUR, max_bits));
        unsigned int bits = safe_min;

        if (bits < SIXTY_FOUR && count > UINT8_MAX  && bits < SIXTEEN)    { bits = SIXTEEN; }
        if (bits < SIXTY_FOUR && count > UINT16_MAX && bits < THIRTY_TWO) { bits = THIRTY_TWO; }
        if (bits < SIXTY_FOUR && count > UINT32_MAX && bits < SIXTY_FOUR) { bits = SIXTY_FOUR; }
        if (bits > safe_max) { bits = safe_max; }

        return llvm::IntegerType::get(ctx, bits);
    }

    inline llvm::Type * select_int_type(llvm::LLVMContext &ctx, uint64_t count) noexcept {
        return select_int_type_range(ctx, count, THIRTY_TWO, SIXTY_FOUR);
    }

    inline llvm::Type * select_int_type(
        llvm::LLVMContext &ctx,
        uint64_t count,
        uint64_t threshold,
        unsigned int min_bits = THIRTY_TWO
    ) noexcept {
        if (count > threshold) {
            return llvm::Type::getInt64Ty(ctx);
        }
        return select_int_type_range(ctx, count, min_bits, SIXTY_FOUR);
    }

    inline bool validate_int_type(llvm::Type *flagTy) noexcept {
        return flagTy != nullptr && (flagTy->isIntegerTy(THIRTY_TWO) || flagTy->isIntegerTy(SIXTY_FOUR));
    }

    inline bool validate_any_type(
        llvm::Type *flagTy,
        unsigned int min_bits = EIGHT,
        unsigned int max_bits = SIXTY_FOUR
    ) noexcept {
        if (flagTy == nullptr || !flagTy->isIntegerTy()) { return false; }
        const unsigned int bits = flagTy->getScalarSizeInBits();
        const bool valid_bits = (bits == EIGHT || bits == SIXTEEN || bits == THIRTY_TWO || bits == SIXTY_FOUR);
        return valid_bits && bits >= min_bits && bits <= max_bits;
    }

    inline llvm::Type * select_int_type(llvm::LLVMContext &ctx, llvm::Value *raw_id, size_t total_threads) {
        auto *hw_ty    = raw_id->getType();
        auto *min_ty   = toolkit::select_int_type(ctx, total_threads);
        const auto hw_bits  = hw_ty->getScalarSizeInBits();
        const auto min_bits = min_ty->getScalarSizeInBits();
        return (hw_bits >= min_bits) ? hw_ty : min_ty;
    }

    inline llvm::Type * select_llvm_index_Type(llvm::IRBuilder<> &b, GPUArchitecture &local_gpu, uint64_t ref_number) {
        auto *raw_bid = get_blockId_x(b, local_gpu);
        return select_int_type(b.getContext(), raw_bid, ref_number);
    }

    inline llvm::Type * select_llvm_index_Type(llvm::IRBuilder<> &b,  llvm::Value *raw_id, uint64_t ref_number) {
        return select_int_type(b.getContext(), raw_id, ref_number);
    }

    inline llvm::Type * select_llvm_index_Type(llvm::IRBuilder<> &b, GPUArchitecture &local_gpu) {
        auto *raw_bid = get_blockId_x(b, local_gpu);
        return raw_bid->getType();
    }

    inline llvm::Value * cast_index(
        llvm::IRBuilder<> &b,
        llvm::Value *val,
        llvm::Type *targetTy,
        const char *name = ""
    ) {
        return (val->getType() == targetTy)
            ? val
            : b.CreateZExtOrTrunc(val, targetTy, name);
    }

} // namespace toolkit

#endif // TOOLKIT_SELECT_TYPE_H