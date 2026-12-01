#include "codegen/fem/update_phi/check.h"
#include "codegen/fem/update_phi/toolkit.h"
#include <array>
#include <bit>
#include <cstdint>

namespace codegen::fem::jacobi::update_phi::check {

namespace {

struct check_ctx {
    llvm::Type * doubleType;
    unsigned int vector_width = 1;
    double rtol = 1.0e-6;
    double atol = 1.0e-12;
    llvm::Value * b_scale_val = nullptr;
};

struct check_ir_ctx {
    llvm::IRBuilder<> &b;
    llvm::Function *llvm_func;
    llvm::Value *shared_stop_ptr;
    llvm::Type *doubleType;
    llvm::Type *i32Ty;
    llvm::Align i32_align;
    unsigned int vector_width;
    double rtol;
    double atol;
    const std::array<uint32_t, 3> &tpb;
    uint32_t threads_per_block_scal;
    loop::vars &l00;
};

inline llvm::Value * check_true_residual_converged(
    llvm::IRBuilder<> &b,
    const check_ctx *c0,
    llvm::Value *total_res,
    llvm::Type *vecTy,
    llvm::Value *stop_i1
) {
    auto *m         = b.GetInsertBlock()->getModule();
    auto *fabs_func = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::fabs, {vecTy});
    auto *abs_res   = b.CreateCall(fabs_func, {total_res}, "abs_true_res");

    auto *rtol_scal = llvm::ConstantFP::get(c0->doubleType, c0->rtol);
    auto *atol_scal = llvm::ConstantFP::get(c0->doubleType, c0->atol);
    auto *rel_scal  = b.CreateFMul(c0->b_scale_val, rtol_scal, "rel_tol_scal");
    auto *tol_scal  = b.CreateFAdd(rel_scal, atol_scal, "tol_scal");

    llvm::Value *tol_vec = (c0->vector_width > 1)
        ? b.CreateVectorSplat(c0->vector_width, tol_scal)
        : tol_scal;

    auto *cmp_i1 = b.CreateFCmpOLE(abs_res, tol_vec, "cmp_true_res");

    llvm::Value *scalar_cmp = (c0->vector_width > 1)
        ? b.CreateExtractElement(cmp_i1, uint64_t(0))
        : cmp_i1;

    if (c0->vector_width > 1) {
        for (unsigned int v = 1; v < c0->vector_width; ++v) {
            auto *ext = b.CreateExtractElement(cmp_i1, v);
            scalar_cmp = b.CreateAnd(scalar_cmp, ext, "accumulated_and");
        }
    }

    return b.CreateAnd(scalar_cmp, stop_i1, "update_stop");
}

inline llvm::Value * update_phi_and_check_true_res(
    llvm::IRBuilder<> &b,
    const check_ctx *c0,
    llvm::Value *i,
    llvm::Value *stop_i1
) {
    auto *func = b.GetInsertBlock()->getParent();
    using p = ArgOrder;
    auto adv = detail::advance_phi_step(
        b,
        func->getArg(static_cast<unsigned>(p::PHI)),
        func->getArg(static_cast<unsigned>(p::RHO)),
        func->getArg(static_cast<unsigned>(p::RES)),
        func->getArg(static_cast<unsigned>(p::DIAG)),
        i,
        c0->doubleType,
        c0->vector_width
    );
    return check_true_residual_converged(b, c0, adv.total_res, adv.vecTy, stop_i1);
}

inline void ir_func(check_ir_ctx &s) {
    auto &b    = s.b;
    auto *func = s.llvm_func;
    auto *m    = func->getParent();
    auto &ctx  = m->getContext();

    auto *shared_bb = llvm::BasicBlock::Create(ctx, "shared_and", func);
    auto *global_bb = llvm::BasicBlock::Create(ctx, "global_and", func);
    auto *end_bb    = llvm::BasicBlock::Create(ctx, "end", func);

    const bool is_float   = (s.doubleType != nullptr) && s.doubleType->isFloatTy();
    const double eff_rtol = (s.rtol > 0.0) ? s.rtol : (is_float ? 1.0e-4 : 1.0e-6);
    const double eff_atol = (s.atol > 0.0) ? s.atol : (is_float ? 1.0e-6 : 1.0e-12);

    auto *b_scale_ptr = func->getArg(static_cast<unsigned>(ArgOrder::B_SCALE_PTR));
    auto *b_scale_val = b.CreateLoad(s.doubleType, b_scale_ptr, "b_scale_val");

    check_ctx vec_ctx{
        .doubleType   = s.doubleType,
        .vector_width = s.vector_width,
        .rtol         = eff_rtol,
        .atol         = eff_atol,
        .b_scale_val  = b_scale_val
    };
    check_ctx scalar_ctx{
        .doubleType   = s.doubleType,
        .vector_width = 1,
        .rtol         = eff_rtol,
        .atol         = eff_atol,
        .b_scale_val  = b_scale_val
    };

    auto lp = codegen::loop::parameters(&s.l00);

    auto scalar_fn = [scalar_ctx](llvm::IRBuilder<> &builder, llvm::Value *idx, llvm::Value *acc_stop) {
        return update_phi_and_check_true_res(builder, &scalar_ctx, idx, acc_stop);
    };
    auto vec_fn = [vec_ctx](llvm::IRBuilder<> &builder, llvm::Value *idx, llvm::Value *acc_stop) {
        return update_phi_and_check_true_res(builder, &vec_ctx, idx, acc_stop);
    };
    auto unrolled_fn = codegen::loop::unroll_func(lp.stride, lp.indexType, lp.unroll_N, vec_fn);

    llvm::Value *init_stop_i1 = llvm::ConstantInt::getTrue(ctx);
    auto [main_end_phi, main_stop_i1] = detail::reduction_loop_builder(
        b, unrolled_fn, lp.safe_main_end, lp.gid, lp.chunk_stride, init_stop_i1
    );

    llvm::Value *current_stop_i1 = main_stop_i1;
    if (lp.needs_rest) {
        auto [rest_end_phi, rest_stop_i1] = detail::reduction_loop_builder(
            b, scalar_fn, lp.N_particle_val, main_end_phi, lp.stride, main_stop_i1
        );
        (void)rest_end_phi;
        current_stop_i1 = rest_stop_i1;
    }

    b.CreateBr(shared_bb);
    b.SetInsertPoint(shared_bb);

    GPUArchitecture gpu(m->getTargetTriple().str());
    auto *tid = detail::compute_flat_tid(b, gpu, s.i32Ty, s.tpb);

    auto *block_ok_i32 = detail::and_by_shared_memory(
        b, tid, s.shared_stop_ptr, current_stop_i1, s.i32Ty, s.threads_per_block_scal
    );

    llvm::Value *ZERO_INT = llvm::ConstantInt::get(s.i32Ty, 0);
    auto *is_tid_0 = b.CreateICmpEQ(tid, ZERO_INT, "is_tid_0");
    b.CreateCondBr(is_tid_0, global_bb, end_bb);

    b.SetInsertPoint(global_bb);
    auto *global_stop_ptr = func->getArg(static_cast<unsigned>(ArgOrder::STOP_GLOBAL_PTR));
    b.CreateAtomicRMW(
        llvm::AtomicRMWInst::And,
        global_stop_ptr,
        block_ok_i32,
        s.i32_align,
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

    auto *i32Ty = llvm::Type::getInt32Ty(ctx);
    const uint64_t elem_bytes = (c0->Wrap_N >= 8) ? static_cast<uint64_t>(c0->Wrap_N / 8) : 4;
    const llvm::Align i32_align(std::bit_ceil(elem_bytes));

    std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
    auto *funcTy    = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), funcInputTys, false);
    auto *llvm_func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
    llvm_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto *sharedStopArrayTy = llvm::ArrayType::get(i32Ty, threads_per_block_scal);
    auto *shared_stop_ptr   = new llvm::GlobalVariable(
        c0->m,
        sharedStopArrayTy,
        false,
        llvm::GlobalValue::InternalLinkage,
        llvm::UndefValue::get(sharedStopArrayTy),
        c0->func_name + "_shared_stop",
        nullptr,
        llvm::GlobalValue::NotThreadLocal,
        shared_memory_llvm_index
    );

    loop::vars l00{
        .b                 = b,
        .N_particle        = c0->node_N,
        .threads_per_block = c0->threads_per_block,
        .blocks_per_grid   = c0->blocks_per_grid,
        .unroll_N          = c0->unroll_N
    };

    check_ir_ctx ir_s{
        .b                      = b,
        .llvm_func              = llvm_func,
        .shared_stop_ptr        = shared_stop_ptr,
        .doubleType             = c0->doubleType,
        .i32Ty                  = i32Ty,
        .i32_align              = i32_align,
        .vector_width           = c0->vecter_width,
        .rtol                   = c0->rtol,
        .atol                   = c0->atol,
        .tpb                    = tpb,
        .threads_per_block_scal = threads_per_block_scal,
        .l00                    = l00
    };

    auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", llvm_func);
    b.SetInsertPoint(entry_bb);

    ir_func(ir_s);

    b.CreateRetVoid();
}

} // namespace codegen::fem::jacobi::update_phi::check
