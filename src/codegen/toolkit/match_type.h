#ifndef TOOLKIT_MATCH_TYPE_H
#define TOOLKIT_MATCH_TYPE_H

#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>

namespace toolkit::match_type {

    // 自動取得與浮點數等寬（或對齊至 2 的次方）的整數型別
    inline llvm::Type * integer (llvm::Type *fpTy, bool alignToPowerOf2 = true) {
        assert(fpTy && fpTy->isFPOrFPVectorTy() && "Expected floating-point or FP vector type");

        unsigned bitWidth = fpTy->getScalarSizeInBits();
        assert(bitWidth > 0 && "Invalid scalar bit width (e.g., x86_amx or void)");

        // 處理像 x86_fp80 (80 bits) 這類非標準寬度，向上對齊至 128 bits
        if (alignToPowerOf2 && !llvm::isPowerOf2_32(bitWidth)) {
            bitWidth = llvm::PowerOf2Ceil(bitWidth);
        }

        llvm::Type *scalarIntTy = llvm::IntegerType::get(fpTy->getContext(), bitWidth);

        // 若輸入是 Vector（例如 <4 x float>），自動回傳對應的 <4 x i32>
        if (auto *vecTy = llvm::dyn_cast<llvm::VectorType>(fpTy)) {
            return llvm::VectorType::get(scalarIntTy, vecTy->getElementCount());
        }

        return scalarIntTy;
    }

} // namespace toolkit::match_type

#endif // TOOLKIT_MATCH_TYPE_H