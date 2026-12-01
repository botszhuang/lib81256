#include "init.h"
#include <llvm/IR/Value.h>

namespace codegen::leapfrog::A {

typedef struct {
    llvm::VectorType * vecTy ;
    llvm::Value * global_out_A_ptr ;
    llvm::Value * global_in_X_ptr ;
    llvm::Value * scalar_0_5 ;
    llvm::Value * zeroFP ;
} a_x_struct ;

inline void a_x_func ( llvm::IRBuilder<> &b , a_x_struct *a , llvm::Value * index ){
    auto in_X_ptr = b.CreateGEP ( a->vecTy, a->global_in_X_ptr , index , "current_in_X") ;
    auto in_X = b.CreateLoad( a->vecTy, in_X_ptr , "x_vec") ;
    (void)in_X;

    auto *vecType = llvm::cast<llvm::VectorType>(a->vecTy);
    auto update_A = llvm::Constant::getNullValue(vecType);

    auto out_A_ptr = b.CreateGEP(a->vecTy, a->global_out_A_ptr , index, "out_A" );
    b.CreateStore( update_A , out_A_ptr);
}

template <typename T1>
void codegen( var<T1> &va ) {
    llvm::LLVMContext &ctx = va.m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));

    auto funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
    auto func = llvm::Function::Create(funcTy, LLVMextlink, va.func_name, &va.m);
    func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto doubleTy = mapToLLVMtype(va.dt, ctx);
    auto scalar_0_5_val = llvm::ConstantFP::get(doubleTy, 0.5);
    auto zeroFP_val = llvm::ConstantFP::get(doubleTy, 0.0);
    auto ec = llvm::ElementCount::getFixed(va.veritice_dim);

    a_x_struct a ;
    a.vecTy = llvm::FixedVectorType::get( doubleTy, va.veritice_dim );
    a.global_out_A_ptr = func->getArg(static_cast<unsigned>(ArgOrder::A_OUT));
    a.global_in_X_ptr  = func->getArg(static_cast<unsigned>(ArgOrder::X_IN));
    a.scalar_0_5 = llvm::ConstantVector::getSplat(ec, scalar_0_5_val);
    a.zeroFP = llvm::ConstantVector::getSplat(ec, zeroFP_val);

    loop::vars l00 {
        .b = b,
        .N_particle = va.particle_N,
        .threads_per_block = va.threads_per_block,
        .blocks_per_grid = va.blocks_per_grid,
        .unroll_N = va.unroll_N,
        .kernel_body_func = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
            a_x_func(builder, &a, idx);
        }
    };
    auto * entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
    loop::codegen( &l00 , entry_bb );
    b.CreateRetVoid();
}

template void codegen<double>(var<double>&);
template void codegen<float>(var<float>&);

} // namespace codegen::leapfrog::A
