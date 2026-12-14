#include "codegen/fem/update_phi/step.h"
#include "codegen/fem/update_phi/toolkit.h"
#include <stdexcept>

namespace codegen::fem::jacobi::update_phi::step {

namespace {

inline void update_phi_only(
    llvm::IRBuilder<> &b,
    llvm::Function *func,
    llvm::Type *doubleType,
    unsigned int vector_width,
    double omega,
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
        vector_width,
        omega
    );
}

} // namespace

void codegen(vars *c0) {
    if (c0->func_name.empty()) return;
    if (c0->vecter_width != 1) {
        throw std::runtime_error("FEM Jacobi step codegen error: vecter_width != 1 requires vector-strided loop support.");
    }

    llvm::LLVMContext &ctx = c0->m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
    auto *funcTy    = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), funcInputTys, false);
    auto *llvm_func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
    llvm_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto *doubleType = c0->doubleType;
    const auto vec_w = static_cast<unsigned int>(c0->vecter_width);
    const double omega = c0->omega;

    loop::vars l00{
        .b                 = b,
        .N_particle        = c0->node_N,
        .threads_per_block = c0->threads_per_block,
        .blocks_per_grid   = c0->blocks_per_grid,
        .unroll_N          = c0->unroll_N,
        .kernel_body_func  = [llvm_func, doubleType, vec_w, omega](llvm::IRBuilder<> &builder, llvm::Value *idx) {
            update_phi_only(builder, llvm_func, doubleType, vec_w, omega, idx);
        }
    };

    auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", llvm_func);
    b.SetInsertPoint(entry_bb);

    loop::codegen(&l00);

    b.CreateRetVoid();
}

} // namespace codegen::fem::jacobi::update_phi::step