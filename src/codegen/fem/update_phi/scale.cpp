#include "codegen/fem/update_phi/scale.h"
#include "codegen/fem/update_phi/toolkit.h"

namespace codegen::fem::jacobi::update_phi::scale {

namespace {

struct scale_ir_ctx {
    llvm::IRBuilder<> &b;
    llvm::Function *llvm_func;
    llvm::Value *shared_max_ptr;
    llvm::Type *fpTy;
    llvm::Type *i32Ty;
    llvm::Type *uintTy;
    llvm::Align uint_align;
    const std::array<uint32_t, 3> &tpb;
    uint32_t threads_per_block_scal;
    loop::vars &l00;
};

inline void ir_func(scale_ir_ctx &s) {
    auto &b         = s.b;
    auto *func      = s.llvm_func;
    auto *m         = func->getParent();
    auto &ctx       = m->getContext();
    auto *g_rho_ptr = func->getArg(static_cast<unsigned>(ArgOrder::RHO));

    auto *shared_bb = llvm::BasicBlock::Create(ctx, "shared_max", func);
    auto *global_bb = llvm::BasicBlock::Create(ctx, "global_max", func);
    auto *end_bb    = llvm::BasicBlock::Create(ctx, "end", func);

    auto lp = codegen::loop::parameters(&s.l00);

    auto *fpTy = s.fpTy;
    auto body_fn = [fpTy, m, g_rho_ptr](llvm::IRBuilder<> &builder, llvm::Value *idx, llvm::Value *acc_max) -> llvm::Value * {
        auto *rho_ptr = builder.CreateGEP(fpTy, g_rho_ptr, idx, "rho_ptr");
        auto *rho_val = builder.CreateLoad(fpTy, rho_ptr, "rho_val");

        auto *fabs_fn = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::fabs, {fpTy});
        auto *fmax_fn = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::maxnum, {fpTy});
        auto *abs_rho = builder.CreateCall(fabs_fn, {rho_val}, "abs_rho");
        return builder.CreateCall(fmax_fn, {acc_max, abs_rho}, "next_max");
    };

    llvm::Value *ZERO_FP = llvm::ConstantFP::get(fpTy, 0.0);
    auto [end_idx, thread_max_fp] = detail::reduction_loop_builder(
        b, body_fn, lp.N_particle_val, lp.gid, lp.stride, ZERO_FP
    );
    (void)end_idx;

    b.CreateBr(shared_bb);
    b.SetInsertPoint(shared_bb);

    GPUArchitecture gpu(m->getTargetTriple().str());
    auto *tid = detail::compute_flat_tid(b, gpu, s.i32Ty, s.tpb);

    auto *block_max_fp = detail::fmax_by_shared_memory(
        b, tid, s.shared_max_ptr, thread_max_fp, fpTy, s.i32Ty, s.threads_per_block_scal
    );

    llvm::Value *ZERO_INT = llvm::ConstantInt::get(s.i32Ty, 0);
    auto *is_tid_0 = b.CreateICmpEQ(tid, ZERO_INT, "is_tid_0");
    b.CreateCondBr(is_tid_0, global_bb, end_bb);

    b.SetInsertPoint(global_bb);
    auto *b_scale_ptr   = func->getArg(static_cast<unsigned>(ArgOrder::B_SCALE_PTR));
    auto *block_max_int = b.CreateBitCast(block_max_fp, s.uintTy, "block_max_uint");
    b.CreateAtomicRMW(
        llvm::AtomicRMWInst::UMax,
        b_scale_ptr,
        block_max_int,
        s.uint_align,
        llvm::AtomicOrdering::Monotonic
    );
    b.CreateBr(end_bb);

    b.SetInsertPoint(end_bb);
}

} // namespace

void codegen(vars *c0) {
    if (c0->func_name.empty()) return;

    std::array<uint32_t, 3> tpb{};
    const uint32_t threads_per_block_scal = detail::validate_power_of_two_threads(
        c0->threads_per_block, tpb
    );

    llvm::LLVMContext &ctx = c0->m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
    auto *funcTy    = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), funcInputTys, false);
    auto *llvm_func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
    llvm_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto *i32Ty  = llvm::Type::getInt32Ty(ctx);
    auto *fpTy   = c0->doubleType;
    auto *uintTy = fpTy->isFloatTy()
        ? static_cast<llvm::Type*>(i32Ty)
        : static_cast<llvm::Type*>(llvm::Type::getInt64Ty(ctx));
    const llvm::Align uint_align(fpTy->isFloatTy() ? 4 : 8);

    auto *sharedMaxArrayTy = llvm::ArrayType::get(fpTy, threads_per_block_scal);
    auto *shared_max_ptr   = new llvm::GlobalVariable(
        c0->m,
        sharedMaxArrayTy,
        false,
        llvm::GlobalValue::InternalLinkage,
        llvm::UndefValue::get(sharedMaxArrayTy),
        c0->func_name + "_shared_max",
        nullptr,
        llvm::GlobalValue::NotThreadLocal,
        shared_memory_llvm_index
    );

    loop::vars l00{
        .b                 = b,
        .N_particle        = c0->node_N,
        .threads_per_block = c0->threads_per_block,
        .blocks_per_grid   = c0->blocks_per_grid,
        .unroll_N          = 1
    };

    scale_ir_ctx ir_s{
        .b                      = b,
        .llvm_func              = llvm_func,
        .shared_max_ptr         = shared_max_ptr,
        .fpTy                   = fpTy,
        .i32Ty                  = i32Ty,
        .uintTy                 = uintTy,
        .uint_align             = uint_align,
        .tpb                    = tpb,
        .threads_per_block_scal = threads_per_block_scal,
        .l00                    = l00
    };

    auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", llvm_func);
    b.SetInsertPoint(entry_bb);

    ir_func(ir_s);

    b.CreateRetVoid();
}

} // namespace codegen::fem::jacobi::update_phi::scale
