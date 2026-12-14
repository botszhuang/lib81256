#include "GPUArchitecture.h"
#include <stdexcept>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/IntrinsicsAMDGPU.h>
#include <llvm/IR/IntrinsicsSPIRV.h>
#include <llvm/IR/InlineAsm.h>

GPUArchitecture::GPUArchitecture(const std::string& triple) {
    if (triple.find("nvptx") != std::string::npos) {
        blockIdx_x  = llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x;
        blockIdx_y  = llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_y;
        blockIdx_z  = llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_z;
        threadIdx_x = llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x;
        threadIdx_y = llvm::Intrinsic::nvvm_read_ptx_sreg_tid_y;
        threadIdx_z = llvm::Intrinsic::nvvm_read_ptx_sreg_tid_z;
    }
    else if (triple.find("amdgcn") != std::string::npos) {
        blockIdx_x  = llvm::Intrinsic::amdgcn_workgroup_id_x;
        blockIdx_y  = llvm::Intrinsic::amdgcn_workgroup_id_y;
        blockIdx_z  = llvm::Intrinsic::amdgcn_workgroup_id_z;
        threadIdx_x = llvm::Intrinsic::amdgcn_workitem_id_x;
        threadIdx_y = llvm::Intrinsic::amdgcn_workitem_id_y;
        threadIdx_z = llvm::Intrinsic::amdgcn_workitem_id_z;
    }
    else if (triple.find("spir") != std::string::npos) {
        blockIdx_x         = llvm::Intrinsic::spv_group_id;
        threadIdx_x        = llvm::Intrinsic::spv_thread_id_in_group;
        global_thread_id_x = llvm::Intrinsic::spv_thread_id;
    }
    else {
        throw std::runtime_error("Unsupported GPU target triple: " + triple);
    }
}

inline llvm::Value * get_threadId_xyz(llvm::IRBuilder<> &b, GPUArchitecture & gpu, auto xyz) {
    llvm::Module &m = *(b.GetInsertBlock()->getModule());
    llvm::Function *getThreadIdxX = llvm::Intrinsic::getOrInsertDeclaration(&m, xyz, {});
    return b.CreateCall(getThreadIdxX);
}
llvm::Value * get_threadId_x(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_threadId_xyz(b, gpu, gpu.threadIdx_x);
}
llvm::Value * get_threadId_y(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_threadId_xyz(b, gpu, gpu.threadIdx_y);
}
llvm::Value * get_threadId_z(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_threadId_xyz(b, gpu, gpu.threadIdx_z);
}

inline llvm::Value* get_blockId(llvm::IRBuilder<> &b, GPUArchitecture & gpu, auto gpu_blockIdx_xyz) {
    llvm::Module &m = *(b.GetInsertBlock()->getModule());
    llvm::Function *getBlockIdxX = llvm::Intrinsic::getOrInsertDeclaration(&m, gpu_blockIdx_xyz, {});
    return b.CreateCall(getBlockIdxX);
}
llvm::Value* get_blockId_x(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_blockId(b, gpu, gpu.blockIdx_x);
}
llvm::Value* get_blockId_y(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_blockId(b, gpu, gpu.blockIdx_y);
}
llvm::Value* get_blockId_z(llvm::IRBuilder<> &b, GPUArchitecture & gpu) {
    return get_blockId(b, gpu, gpu.blockIdx_z);
}

int get_constant_memory_llvm_index(const std::string& triple) {
    if (triple.find("nvptx") != std::string::npos) { return 4; }
    else if (triple.find("amdgcn") != std::string::npos) { return 4; }
    else if (triple.find("spir") != std::string::npos) { return 2; }
    else {
        throw std::runtime_error("Unsupported GPU target triple for constant memory: " + triple);
    }
}

void create_block_barrier(llvm::IRBuilder<> &b) {
    llvm::Module &m = *(b.GetInsertBlock()->getModule());
    llvm::Triple triple(m.getTargetTriple());
    llvm::Function * barrier_func = nullptr;
    if (triple.isNVPTX()) {
        llvm::FunctionType * fnTy = llvm::FunctionType::get(b.getVoidTy(), false);
        llvm::InlineAsm * ia = llvm::InlineAsm::get(fnTy, "bar.sync 0;", "~{memory}", /*hasSideEffects=*/true);
        auto * call = b.CreateCall(ia);
        call->addFnAttr(llvm::Attribute::Convergent);
        call->addFnAttr(llvm::Attribute::NoDuplicate);
    }
    else if (triple.isAMDGPU()) {
        barrier_func = llvm::Intrinsic::getOrInsertDeclaration(&m, llvm::Intrinsic::amdgcn_s_barrier, {});
        if (barrier_func) { b.CreateCall(barrier_func); }
    }
    else {
        llvm::FunctionType * fnTy = llvm::FunctionType::get(b.getVoidTy(), false);
        barrier_func = llvm::cast<llvm::Function>(m.getOrInsertFunction("__spirv_ControlBarrier", fnTy).getCallee());
        if (barrier_func) { b.CreateCall(barrier_func); }
    }
}
