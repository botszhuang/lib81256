#pragma once
#include "llvm_ir.h"

   
inline llvm::Value * sum_3_vars ( llvm::IRBuilder<>& b, llvm::Value * a0 , llvm::Value * a1 , llvm::Value* a2 ){
    llvm::Value * sum_tmp = b.CreateFAdd ( a0, a1, "a0 + a1" ) ;
    return b.CreateFAdd ( sum_tmp, a2, "a0 + a1 + a2" ) ;
}

 
