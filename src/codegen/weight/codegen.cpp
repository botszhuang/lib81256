#include "codegen/toolkit/toolkit.h"
#include "hash_table/csr_generics.h"
#include "loop.h"
#include "toolkit/locker.h"
#include "codegen/weight/codegen.h"
#include "codegen/weight/periodic.h"
#include "codegen/weight/weight.h"
#include "nv/nv_helper.h"

namespace codegen::weight {

    template <typename T1>
    void codegen(vars<T1>* c0) {
        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(argOrder::TOTAL), global_memory_ptr(b));
        auto funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);
        auto func = llvm::Function::Create(funcTy, llvm::GlobalValue::ExternalLinkage, c0->func_name, c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);
        auto * entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);

        auto l00 = weight_codegen(b, func, c0);
        loop::codegen(&l00, entry_bb);
        b.CreateRetVoid();
    }
    
    template void codegen(vars<float>* c0);
    template void codegen(vars<double>* c0);
}

namespace codegen::weight::periodic {

    template <typename T1>
    void codegen(vars<T1>* c0) {
        if (!c0->enable) { return; }

        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> wp_funcInputTys(static_cast<std::size_t>(argOrder::TOTAL), global_memory_ptr(b));
        auto wp_func_ty = llvm::FunctionType::get(b.getVoidTy(), wp_funcInputTys, false);
        auto wp_func = llvm::Function::Create(wp_func_ty, llvm::GlobalValue::ExternalLinkage, c0->func_name, c0->m);
        wp_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        auto * wp_entry_bb = llvm::BasicBlock::Create(ctx, "entry", wp_func);
        auto l01 = codegen::weight::periodic::codegen<T1>(b, wp_func, c0, c0->group_size);
        loop::codegen(&l01, wp_entry_bb);
        b.CreateRetVoid();
    }

    template void codegen(vars<float>* c0);
    template void codegen(vars<double>* c0);

} // namespace codegen::weight::periodic
