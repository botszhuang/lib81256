#include "codegen/fem/update_phi/step.h"
#include "codegen/fem/update_phi/toolkit.h"


namespace codegen::fem::jacobi::update_phi::step {

namespace {

struct step_ir_ctx {
    llvm::IRBuilder<> &b;
    llvm::Function *llvm_func;
    llvm::Type *doubleType;
    unsigned int vector_width;
    loop::vars &l00;
};

inline void update_phi_only(
    llvm::IRBuilder<> &b,
    llvm::Function *func,
    llvm::Type *doubleType,
    unsigned int vector_width,
    llvm::Value *i
) {
    using p = ArgOrder;
    (void)detail::advance_phi_step(
        b,
        func->getArg(static_cast<unsigned>(p::PHI)),
        func->getArg(static_cast<unsigned>(p::RHO)),
        func->getArg(static_cast<unsigned>(p::RES)),
        func->getArg(static_cast<unsigned>(p::DIAG)),
        i,
        doubleType,
        vector_width
    );
}

inline void ir_func(step_ir_ctx &s) {
    auto *func       = s.llvm_func;
    auto *doubleType = s.doubleType;
    const auto vec_w = s.vector_width;

    s.l00.kernel_body_func = [func, doubleType, vec_w](llvm::IRBuilder<> &builder, llvm::Value *idx) {
        update_phi_only(builder, func, doubleType, vec_w, idx);
    };

    loop::codegen(&s.l00);
}

} // namespace

void codegen(vars *c0) {
    if (c0->func_name.empty()) return;

    llvm::LLVMContext &ctx = c0->m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
    auto *funcTy    = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), funcInputTys, false);
    auto *llvm_func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
    llvm_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    loop::vars l00{
        .b                 = b,
        .N_particle        = c0->node_N,
        .threads_per_block = c0->threads_per_block,
        .blocks_per_grid   = c0->blocks_per_grid,
        .unroll_N          = c0->unroll_N
    };

    step_ir_ctx ir_s{
        .b            = b,
        .llvm_func    = llvm_func,
        .doubleType   = c0->doubleType,
        .vector_width = c0->vecter_width,
        .l00          = l00
    };

    auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", llvm_func);
    b.SetInsertPoint(entry_bb);

    ir_func(ir_s);

    b.CreateRetVoid();
}

} // namespace codegen::fem::jacobi::update_phi::step
