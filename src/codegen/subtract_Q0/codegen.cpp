#include "init.h"

namespace codegen::subtract_Q0 {

typedef struct {
    llvm::Value * global_Q ;
    llvm::Value * global_Q_0 ;
    llvm::Type * doubleTy ;
} x_struct ;

inline void x_func ( llvm::IRBuilder<> &b
    , x_struct *a
    , llvm::Value * index
    ){
    auto Q_ptr = b.CreateGEP ( a->doubleTy, a->global_Q , index , "current_Q") ;
    auto Q_0_ptr = b.CreateGEP ( a->doubleTy, a->global_Q_0 , index , "current_Q_0") ;

    auto Q = b.CreateLoad( a->doubleTy, Q_ptr , "Q_vec") ;
    auto Q_0 = b.CreateLoad( a->doubleTy, Q_0_ptr , "Q_0_vec") ;

    auto update_Q = b.CreateFSub(Q, Q_0, "new_Q");

    auto out_Q_ptr = b.CreateGEP(a->doubleTy, a->global_Q , index, "out_Q" );
    b.CreateStore( update_Q , out_Q_ptr);
}

template <typename T1>
void codegen( var<T1> &vx ) {
    llvm::LLVMContext &ctx = vx.m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));

    auto funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);
    auto func = llvm::Function::Create(funcTy, LLVMextlink, vx.func_name, &vx.m);
    func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    x_struct a ;
    a.global_Q = func->getArg(static_cast<unsigned>(ArgOrder::Q));
    a.global_Q_0 = func->getArg(static_cast<unsigned>(ArgOrder::Q_0));
    a.doubleTy = vx.doubleTy ;

    loop::vars l00 {
        .b = b,
        .N_particle = vx.node_N,
        .threads_per_block = vx.threads_per_block,
        .blocks_per_grid = vx.blocks_per_grid,
        .unroll_N = vx.unroll_N,
        .kernel_body_func = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
            x_func(builder, &a, idx);
        }
    };

    auto * entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
    loop::codegen( &l00 , entry_bb );
    b.CreateRetVoid();
}

template void codegen<double>(var<double>&);
template void codegen<float>(var<float>&);

} // namespace codegen::subtract_Q0
