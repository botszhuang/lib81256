#include <type_traits>
#include "generics.h"
#include "init.h"
#include "llvm_ir.h"
#include "api.h"
#include "switchboard.h"
#include "codegen/toolkit/vector.h"

namespace codegen::boundary::rebounce {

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
    inline void update_v0(llvm::IRBuilder<>& b, codegen::boundary::generics::func_wall_struct<T1>* g_ptr, llvm::Value* idx, llvm::Value* n_vec) {
        auto v0_ptr = b.CreateInBoundsGEP(g_ptr->doubleVecTy, g_ptr->v0_ptr, idx, "v0_ptr");
        auto v0_vec = b.CreateLoad(g_ptr->doubleVecTy, v0_ptr, "v0_real");

        auto v0_dot           = codegen::vector::dot_product(b, v0_vec, n_vec);
        auto n_TWO_FP         = llvm::ConstantFP::get(g_ptr->doubleTy, -2.0);
        auto n_two_v0_dot     = b.CreateFMul(n_TWO_FP, v0_dot, "n_two_v0_dot");
        auto n_two_v0_dot_vec = b.CreateVectorSplat(2, n_two_v0_dot, "n_two_v0_dot_vec");

        auto v0_new = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {v0_vec->getType()},
            {n_two_v0_dot_vec, n_vec, v0_vec},
            nullptr,
            "v0_new"
        );

        b.CreateStore(v0_new, v0_ptr);
    }

    template<typename T1>
    inline auto update_p1(
        llvm::IRBuilder<>& b,
        codegen::boundary::generics::func_wall_struct<T1>* g_ptr,
        llvm::Value* n_vec,
        llvm::Value* v,
        llvm::Value* p1,
        llvm::Value* t
    ) {
        auto one_fp   = llvm::ConstantFP::get(g_ptr->doubleTy, 1.0);
        auto n_TWO_FP = llvm::ConstantFP::get(g_ptr->doubleTy, -2.0);

        // 1. 精確交點 p_hit = p1 - (1 - t) * v
        auto vn              = codegen::vector::dot_product(b, v, n_vec);
        auto one_minus_t     = b.CreateFSub(one_fp, t, "one_minus_t");
        auto one_minus_t_vec = b.CreateVectorSplat(2, one_minus_t, "one_minus_t_vec");
        auto v_rem           = b.CreateFMul(one_minus_t_vec, v, "v_rem");
        auto p_hit           = b.CreateFSub(p1, v_rem, "p_hit");

        // 2. 鏡像反射位移向量 v_refl = v - 2 * (v·n) * n
        auto n_two_vn     = b.CreateFMul(n_TWO_FP, vn, "n_two_vn");
        auto n_two_vn_vec = b.CreateVectorSplat(2, n_two_vn, "n_two_vn_vec");
        auto v_refl       = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {v->getType()},
            {n_two_vn_vec, n_vec, v},
            nullptr,
            "v_refl"
        );

        // 3. 對剩餘比例設最小安全下限，防止 t = 1 時粒子停在牆線上於下一步誤觸 t = 0
        constexpr double eps_rem_val = std::is_same_v<T1, float> ? 1.0e-4 : 1.0e-6;
        auto eps_rem = llvm::ConstantFP::get(g_ptr->doubleTy, eps_rem_val);
        auto rem     = b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, one_minus_t, eps_rem, nullptr, "rem_safe");
        auto rem_vec = b.CreateVectorSplat(2, rem, "rem_vec");

        // p1_new = p_hit + rem * v_refl
        auto p1_new = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {v->getType()},
            {rem_vec, v_refl, p_hit},
            nullptr,
            "p1_new"
        );

        // 4. p0_new 僅沿第一面牆的向內法向 (-vn * n_vec) 微推 1e-3 * rem，不損失切向距離，確保角落第二面牆精準命中
        auto neg_nudge_fp = llvm::ConstantFP::get(g_ptr->doubleTy, -1.0e-3);
        auto nudge_scal   = b.CreateFMul(neg_nudge_fp, b.CreateFMul(rem, vn), "nudge_scal");
        auto nudge_vec    = b.CreateVectorSplat(2, nudge_scal, "nudge_vec");
        auto p0_new       = b.CreateIntrinsic(
            llvm::Intrinsic::fma,
            {v->getType()},
            {nudge_vec, n_vec, p_hit},
            nullptr,
            "p0_new"
        );

        return std::make_tuple(p1_new, p0_new);
    }

    template<typename T1>
    inline void wrap(generics::BoundaryAction_struc<T1> ba) {
        auto& b   = *ba.b;
        auto g_ptr = ba.g;

        auto n_vec = get_n_vec(b, g_ptr, ba.w);
        update_v0(b, g_ptr, ba.idx, n_vec);

        auto [p1_new, p0_new] = update_p1(b, g_ptr, n_vec, ba.v, ba.p1, ba.t);
        codegen::particle::store(b, g_ptr->doubleVecTy, g_ptr->p1_ptr, ba.idx, p1_new, "p1_new");
        codegen::particle::store(b, g_ptr->doubleVecTy, g_ptr->p0_ptr, ba.idx, p0_new, "p0_new");
    }

    template <typename T1>
    inline auto init_wrap(
        llvm::IRBuilder<>& b,
        llvm::Function* func,
        codegen::boundary::vars<T1>* c0,
        codegen::boundary::generics::func_wall_struct<T1>* g
    ) {
        (void)func;
        codegen::boundary::generics::BoundaryAction<T1> do_wall_wrap = [](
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
            .kernel_body_func  = [g, do_wall_wrap](llvm::IRBuilder<>& builder, llvm::Value* idx) {
                codegen::boundary::generics::func_Wall<T1>(builder, g, idx, do_wall_wrap);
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

} // namespace codegen::boundary::rebounce
