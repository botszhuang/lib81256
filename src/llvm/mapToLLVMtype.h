#ifndef MAP_TO_LLVM_TYPE_H
#define MAP_TO_LLVM_TYPE_H

#include "llvm_ir.h"

   
inline llvm::Type* mapToLLVMtype(int32_t arg, llvm::LLVMContext& C) {
    return llvm::Type::getInt32Ty(C);
}

inline llvm::Type* mapToLLVMtype(uint32_t arg, llvm::LLVMContext& C) {
    return llvm::Type::getInt32Ty(C);
}

inline llvm::Type* mapToLLVMtype(int64_t arg, llvm::LLVMContext& C) {
    return llvm::Type::getInt64Ty(C);
}

inline llvm::Type* mapToLLVMtype(uint64_t arg, llvm::LLVMContext& C) {
    return llvm::Type::getInt64Ty(C);
}
inline llvm::Type* mapToLLVMtype(float arg, llvm::LLVMContext& C) {
    return llvm::Type::getFloatTy(C);
}

inline llvm::Type* mapToLLVMtype(double arg, llvm::LLVMContext& C) {
    return llvm::Type::getDoubleTy(C);
}


#endif