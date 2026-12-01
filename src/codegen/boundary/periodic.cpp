#include <type_traits>
#include "generics.h"
#include "init.h"
#include "llvm_ir.h"
#include "api.h"
#include "switchboard.h"
#include "codegen/toolkit/vector.h"

namespace codegen::boundary::periodic {

    template<typename T1>
    inline auto get_n_vec(llvm::IRBuilder<>& b, codegen::boundary::generics::func_wall_struct<T1>* g_ptr, llvm::Value* w) {
        auto m = b.GetInsertBlock()->getModule();

        auto ww_len_sq = codegen::vector::dot_product(b, w, w);
        auto sqrt_func = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::sqrt, {g_ptr->doubleTy});
        auto w_len     = b.CreateCall(sqrt_func, {ww_len_sq}, "w_len");

        auto wx     = b.CreateExtractElement(w, uint64_t(0), "wx");
        auto wy     = b.CreateExtractElement(w, uint64_t(1), "wy");
        auto neg_wy = b.CreateFNeg(wy, "neg_wy");

        auto wTy        = w->getType();
        auto n_vec0     = b.CreateInsertElement(llvm::PoisonValue::get(wTy), neg_wy, uint64_t(0), "n_vec0");
        auto n_vec_udef = b.CreateInsertElement(n_vec0, wx, uint64_t(1), "n_vec_udef");

        auto w_len_vec = b.CreateVectorSplat(2, w_len, "w_len_vec");
        return b.CreateFDiv(n_vec_udef, w_len_vec, "n_vec");
    }

    template<typename T1>
    inline void wrap(generics::BoundaryAction_struc<T1> ba) {
        auto& b    = *ba.b;
        auto g_ptr = ba.g;

        auto shift_ptr = b.CreateInBoundsGEP(g_ptr->doubleVecTy, g_ptr->shift_table_ptr, ba.edge_idx, "shift_ptr");
        auto shift_vec = b.CreateLoad(g_ptr->doubleVecTy, shift_ptr, "shift_vec");

        // 1. 平移後的精確交點 p_hit_shifted = (p1 - (1 - t) * v) + shift_vec
        auto ONE             = llvm::ConstantFP::get(g_ptr->doubleTy, 1.0);
        auto one_minus_t     = b.CreateFSub(ONE, ba.t, "one_minus_t");
        auto one_minus_t_vec = b.CreateVectorSplat(2, one_minus_t, "one_minus_t_vec");
        auto v_rem           = b.CreateFMul(one_minus_t_vec, ba.v, "v_rem");
        auto p_hit           = b.CreateFSub(ba.p1, v_rem, "p_hit");
        auto p_hit_shifted   = b.CreateFAdd(p_hit, shift_vec, "p_hit_shifted");

        // 2. 對剩餘比例設最小安全下限，計算 new_p1 = p_hit_shifted + rem * v
        constexpr double eps_rem_val = std::is_same_v<T1, float> ? 1.0e-4 : 1.0e-6;
        auto eps_rem = llvm::ConstantFP::get(g_ptr->doubleTy, eps_rem_val);
        auto rem     = b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, one_minus_t, eps_rem, nullptr, "rem_safe");
        auto rem_vec = b.CreateVectorSplat(2, rem, "rem_vec");

        auto new_p1 = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {ba.v->getType()},
            {rem_vec, ba.v, p_hit_shifted},
            nullptr,
            "new_p1"
        );

        // 3. new_p0 僅沿目標週期邊界的向內法向 (+vn * n_vec) 微推 1e-3 * rem，避免跳過角落第二面邊界
        auto n_vec        = get_n_vec(b, g_ptr, ba.w);
        auto vn           = codegen::vector::dot_product(b, ba.v, n_vec);
        auto pos_nudge_fp = llvm::ConstantFP::get(g_ptr->doubleTy, 1.0e-3);
        auto nudge_scal   = b.CreateFMul(pos_nudge_fp, b.CreateFMul(rem, vn), "nudge_scal");
        auto nudge_vec    = b.CreateVectorSplat(2, nudge_scal, "nudge_vec");

        auto new_p0 = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {ba.v->getType()},
            {nudge_vec, n_vec, p_hit_shifted},
            nullptr,
            "new_p0"
        );

        codegen::particle::store(b, g_ptr->doubleVecTy, g_ptr->p1_ptr, ba.idx, new_p1, "p1");
        codegen::particle::store(b, g_ptr->doubleVecTy, g_ptr->p0_ptr, ba.idx, new_p0, "p0");
    }

    template <typename T1>
    inline auto init_wrap(
        llvm::IRBuilder<>& b,
        llvm::Function* func,
        codegen::boundary::vars<T1>* c0,
        codegen::boundary::generics::func_wall_struct<T1>* g
    ) {
        (void)func;
        codegen::boundary::generics::BoundaryAction<T1> do_periodic_wrap = [](
            codegen::boundary::generics::BoundaryAction_struc<T1> ba
        ) {
            wrap(ba);
        };

        auto l_threads = c0->threads_per_block;
        l_threads[2] = 1;

        loop::vars l00 {
            .b                 = b,
            .N_particle        = c0->particle_N,
            .threads_per_block = l_threads,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [g, do_periodic_wrap](llvm::IRBuilder<>& builder, llvm::Value* idx) {
                codegen::boundary::generics::func_Wall<T1>(builder, g, idx, do_periodic_wrap);
            }
        };

        return l00;
    }

    template <typename T1>
    void codegen(codegen::boundary::vars<T1>* c0) {
        if (!c0->enable || c0->func_name.empty()) return;
        codegen::boundary::generics::switchboard<argOrder>(c0, c0->func_name, init_wrap<T1>);
    }

    template void codegen(codegen::boundary::vars<float>* c0);
    template void codegen(codegen::boundary::vars<double>* c0);

} // namespace codegen::boundary::periodic
