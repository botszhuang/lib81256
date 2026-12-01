#ifndef GPUArchitecture_H
#define GPUArchitecture_H

#include "llvm_ir.h"

struct GPUArchitecture {

    llvm::Intrinsic::ID blockIdx_x;
    llvm::Intrinsic::ID blockIdx_y;
    llvm::Intrinsic::ID blockIdx_z;
    llvm::Intrinsic::ID threadIdx_x;
    llvm::Intrinsic::ID threadIdx_y;
    llvm::Intrinsic::ID threadIdx_z;

    llvm::Intrinsic::ID global_thread_id_x; // spirv only

    GPUArchitecture(const std::string& triple) ;
};

llvm::Value* get_threadId_x ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );
llvm::Value* get_threadId_y ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );
llvm::Value* get_threadId_z ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );
llvm::Value* get_blockId_x  ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );
llvm::Value* get_blockId_y  ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );
llvm::Value* get_blockId_z  ( llvm::IRBuilder<> &b , GPUArchitecture & gpu );

void create_block_barrier(llvm::IRBuilder<> &b );

#endif