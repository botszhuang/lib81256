#ifndef LLVM_TYPE_MACRO_H
#define LLVM_TYPE_MACRO_H

#include "llvm_ir.h"

#include <cstdint>

#define mySize_t size_t
#define myInt int
#define myUint unsigned int

using threadTy = std::array<unsigned int, 3>;

#define voidType(b)    (b.getVoidTy())
#define global_memory_ptr(b) (b.getPtrTy(1))
#define shared_memory_ptr(b) (b.getPtrTy(3))


#define global_memory_index  1 
#define shared_memory_llvm_index  3
#define LLVMextlink (llvm::Function::ExternalLinkage)

#endif