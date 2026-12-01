#include "init.h"

namespace codegen::leapfrog::X {

typedef struct {
    llvm::Value * global_out_X_ptr ;
    llvm::Value * global_in_X_ptr ;
    llvm::Value * global_in_V_ptr ;
    llvm::Value * dt_vec ;
    llvm::Type * doubleTy ;
    llvm::FixedVectorType * doubleVecTy ;
    llvm::Function * fmaFunc ;
} xxvt_struct ;

inline void x_x_vt ( llvm::IRBuilder<> &b
    , xxvt_struct *a
    , llvm::Value * index
    ){
    auto in_X_ptr = b.CreateGEP ( a->doubleVecTy, a->global_in_X_ptr , index , "current_in_X") ;
    auto in_V_ptr = b.CreateGEP ( a->doubleVecTy, a->global_in_V_ptr , index , "current_in_V") ;

    auto in_X = b.CreateLoad( a->doubleVecTy, in_X_ptr , "x_vec") ;
    auto in_V = b.CreateLoad( a->doubleVecTy, in_V_ptr , "v_vec") ;

    auto update_X = b.CreateCall(a->fmaFunc, { in_V, a->dt_vec, in_X }, "new_x");

    auto out_X_ptr = b.CreateGEP(a->doubleVecTy, a->global_out_X_ptr , index, "out_X" );
    b.CreateStore( update_X , out_X_ptr);
}

template <typename T1>
void codegen( var<T1> &vx ) {
    llvm::LLVMContext &ctx = vx.m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));

    auto funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);
    auto func = llvm::Function::Create(funcTy, LLVMextlink, vx.func_name, &vx.m);
    func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto doubleTy = mapToLLVMtype(vx.dt, ctx);
    auto doubleVecTy = llvm::FixedVectorType::get(doubleTy, vx.veritice_dim);
    auto ec = llvm::ElementCount::getFixed(vx.veritice_dim);
    auto dt_val = llvm::ConstantFP::get(doubleTy, vx.dt);

    xxvt_struct a ;
    a.global_out_X_ptr = func->getArg(static_cast<unsigned>(ArgOrder::X_OUT));
    a.global_in_X_ptr  = func->getArg(static_cast<unsigned>(ArgOrder::X_IN));
    a.global_in_V_ptr  = func->getArg(static_cast<unsigned>(ArgOrder::V_IN));
    a.dt_vec = llvm::ConstantVector::getSplat(ec, dt_val);
    a.doubleTy = doubleTy ;
    a.doubleVecTy = doubleVecTy ;
    a.fmaFunc = llvm::Intrinsic::getOrInsertDeclaration(&vx.m, llvm::Intrinsic::fma, { doubleVecTy });

    loop::vars l00 {
        .b = b,
        .N_particle = vx.particle_N,
        .threads_per_block = vx.threads_per_block,
        .blocks_per_grid = vx.blocks_per_grid,
        .unroll_N = vx.unroll_N,
        .kernel_body_func = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
            x_x_vt(builder, &a, idx);
        }
    };

    auto * entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
    loop::codegen( &l00 , entry_bb );

    b.CreateRetVoid();
}

template void codegen<double>(var<double>&);
template void codegen<float>(var<float>&);

} // namespace codegen::leapfrog::X
