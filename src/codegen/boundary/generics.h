#ifndef CODEGEN_BOUNDARY_GENERICS_H
#define CODEGEN_BOUNDARY_GENERICS_H

#include <cstdint>
#include <type_traits>
#include "init.h"
#include "codegen/toolkit/locker.h"
#include "codegen/toolkit/read_particle.h"
#include "hash_table/csr_generics.h"
#include "hash_table/spatial_virtual_grid.h"
#include "loop.h"
#include "codegen/toolkit/vector.h"

namespace codegen::boundary::generics {

    template <typename T1>
    struct func_wall_struct {
        llvm::Value * p0_ptr; // old
        llvm::Value * p1_ptr; // current
        llvm::Value * v0_ptr; // old
        llvm::Value * wall_index_ptr;
        llvm::Value * wall_table_ptr;
        llvm::Type * doubleTy;
        llvm::Type * doubleVecTy;
        llvm::Type * intTy;
        const spatial_virtual_grid::vGridConfig<T1> config;
        llvm::Value * edge_hash_table_max;
        llvm::Value * dim;
        llvm::Value * shift_table_ptr;
        llvm::Value * edge_list_ptr;
        llvm::Value * node_list_ptr;
        llvm::Value * P_is_cross_ptr;
        codegen::boundary::LABEL label;
        // locker for shared memory synchronization
        llvm::Value * flag_sharedArray;
        llvm::ArrayType * sharedArrayTy;
        myUint threads_per_block_0;
    };

    template <typename T1>
    struct BoundaryAction_struc {
        llvm::IRBuilder<>* b;
        func_wall_struct<T1>* g;
        llvm::Value* idx;
        llvm::Value* edge_idx;
        llvm::Value* p1;
        llvm::Value* v;
        llvm::Value* w;
        llvm::Value* t;
    };

    template <typename T1>
    using BoundaryAction = std::function<void(BoundaryAction_struc<T1>)>;

    template <typename T1>
    using InitWrap = std::function<loop::vars(
        llvm::IRBuilder<>& b,
        llvm::Function* func,
        codegen::boundary::vars<T1>* c0,
        func_wall_struct<T1>* g
    )>;

    template <typename T1>
    inline auto check_parallel_and_vectors(llvm::IRBuilder<>& b, func_wall_struct<T1>* g, llvm::Value* D) {
        constexpr double par_eps = std::is_same_v<T1, float> ? 1.0e-7 : 1.0e-12;
        auto epsilon   = llvm::ConstantFP::get(g->doubleTy, par_eps);
        auto m         = b.GetInsertBlock()->getModule();
        auto fabs_func = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::fabs, {g->doubleTy});
        auto abs_D     = b.CreateCall(fabs_func, {D}, "abs_D");

        return b.CreateFCmpOLT(abs_D, epsilon, "is_parallel");
    }

    template <typename T1>
    inline auto compute_t_and_u(
        llvm::IRBuilder<>& b,
        func_wall_struct<T1>* g_ptr,
        llvm::Value* e0,
        llvm::Value* p0,
        llvm::Value* v,
        llvm::Value* w,
        llvm::Value* D
    ) {
        (void)g_ptr;
        auto e0_minus_p0         = b.CreateFSub(e0, p0);
        auto e0_minus_p0_cross_w = codegen::vector::cross_product_2D(b, e0_minus_p0, w);
        auto e0_minus_p0_cross_v = codegen::vector::cross_product_2D(b, e0_minus_p0, v);

        auto t = b.CreateFDiv(e0_minus_p0_cross_w, D, "param_t");
        auto u = b.CreateFDiv(e0_minus_p0_cross_v, D, "param_u");

        return std::make_tuple(t, u);
    }

    template <typename T1>
    inline auto isCross(
        llvm::IRBuilder<>& b,
        func_wall_struct<T1>* g,
        llvm::Value* e0,
        llvm::Value* p0,
        llvm::Value* v,
        llvm::Value* w,
        llvm::Value* D
    ) {
        auto [t, u] = compute_t_and_u<T1>(b, g, e0, p0, v, w, D);

        // 閉區間 [-eps_u, 1 + eps_u] 涵蓋 u = 0 與 u = 1 兩端點，消除同指共用頂點的穿牆縫隙
        constexpr double eps_u_val = std::is_same_v<T1, float> ? 1.0e-5 : 1.0e-9;
        const bool is_first_pass =
            (g->label == codegen::boundary::LABEL::periodic_init ||
             g->label == codegen::boundary::LABEL::rebounce_init);
        // 二次角落檢查容許極微小負值 (-1e-7)，吸收旋轉角落交點的浮點捨入誤差（第一面牆因法向內推 t 約為 -1e-3，絕不誤觸）
        const double t_min_val = is_first_pass
            ? 0.0
            : (std::is_same_v<T1, float> ? -1.0e-5 : -1.0e-7);

        auto T_MIN_FP = llvm::ConstantFP::get(g->doubleTy, t_min_val);
        auto ONE_FP   = llvm::ConstantFP::get(g->doubleTy, 1.0);
        auto U_MIN_FP = llvm::ConstantFP::get(g->doubleTy, -eps_u_val);
        auto U_MAX_FP = llvm::ConstantFP::get(g->doubleTy, 1.0 + eps_u_val);

        auto t_ge_min = b.CreateFCmpOGE(t, T_MIN_FP, "t_ge_min");
        auto t_le_1   = b.CreateFCmpOLE(t, ONE_FP,   "t_le_1");
        auto u_ge_min = b.CreateFCmpOGE(u, U_MIN_FP, "u_ge_min");
        auto u_le_max = b.CreateFCmpOLE(u, U_MAX_FP, "u_le_max");

        auto t_valid = b.CreateAnd(t_ge_min, t_le_1,   "t_valid");
        auto u_valid = b.CreateAnd(u_ge_min, u_le_max, "u_valid");

        auto is_intersecting = b.CreateAnd(t_valid, u_valid, "is_intersecting");
        return std::make_tuple(is_intersecting, t);
    }

    template <typename T1>
    inline auto any_edge(llvm::IRBuilder<>& b, func_wall_struct<T1>* g0, llvm::Value* p0) {
        auto p0_grid_index = spatial_virtual_grid::llvm_ir::compute_grid_index(
            b, p0, g0->config, g0->doubleTy, g0->intTy
        );

        auto index_ptr = b.CreateInBoundsGEP(g0->intTy, g0->wall_index_ptr, p0_grid_index, "start_ptr");

        auto intTy_2vec = llvm::FixedVectorType::get(g0->intTy, 2);
        const auto& DL  = b.GetInsertBlock()->getModule()->getDataLayout();
        auto idx_vec     = b.CreateAlignedLoad(intTy_2vec, index_ptr, DL.getABITypeAlign(g0->intTy), "start_val");
        auto idx_current = b.CreateExtractElement(idx_vec, uint64_t(0), "current_idx");
        auto idx_next    = b.CreateExtractElement(idx_vec, uint64_t(1), "next_index");

        return std::make_tuple(idx_current, idx_next);
    }

    template <typename T1>
    inline auto is_z_active(llvm::IRBuilder<>& b, func_wall_struct<T1>* g0, llvm::Value* idx_current, llvm::Value* idx_next) {
        struct GPUArchitecture gpu(b.GetInsertBlock()->getModule()->getTargetTriple().str());
        auto z_thread_id     = get_threadId_z(b, gpu);
        auto z_thread_id_ext = b.CreateZExtOrTrunc(z_thread_id, g0->intTy, "z_thread_ext");

        auto num_edges   = b.CreateSub(idx_next, idx_current, "num_edges");
        auto is_active_z = b.CreateICmpULT(z_thread_id_ext, num_edges, "is_active_z");

        return std::make_tuple(is_active_z, z_thread_id_ext);
    }

    template <typename T1>
    inline auto label_func(llvm::IRBuilder<>& b, func_wall_struct<T1>* g, llvm::Value* idx) {
        auto i8Ty        = llvm::Type::getInt8Ty(b.getContext());
        auto isCross_ptr = b.CreateInBoundsGEP(i8Ty, g->P_is_cross_ptr, idx, "isCross_ptr");

        llvm::Value* do_check_bool = b.getTrue();

        if (g->label == codegen::boundary::LABEL::periodic_second) {
            // BP1：檢查曾於 BP0 (periodic_init=1) 或 BW0 (rebounce_init=2) 發生碰撞的粒子
            auto isCross_val = b.CreateLoad(i8Ty, isCross_ptr, "isCross");
            auto i8None      = llvm::ConstantInt::get(i8Ty, static_cast<uint8_t>(codegen::boundary::LABEL::none));
            do_check_bool    = b.CreateICmpNE(isCross_val, i8None, "do_check_bp1");
        } else if (g->label == codegen::boundary::LABEL::rebounce_second) {
            // BW1：檢查曾於 BW0 (rebounce_init=2) 或 BP1 (periodic_second=3) 發生碰撞的粒子
            auto isCross_val = b.CreateLoad(i8Ty, isCross_ptr, "isCross");
            auto i8Rebounce  = llvm::ConstantInt::get(i8Ty, static_cast<uint8_t>(codegen::boundary::LABEL::rebounce_init));
            do_check_bool    = b.CreateICmpUGE(isCross_val, i8Rebounce, "do_check_bw1");
        }

        return std::make_tuple(do_check_bool, isCross_ptr);
    }

    template <typename T1>
    inline void func_Wall(llvm::IRBuilder<>& b, func_wall_struct<T1>* g0, llvm::Value* idx, const BoundaryAction<T1>& apply_wrap) {
        auto current_func     = b.GetInsertBlock()->getParent();
        auto read_P_block     = llvm::BasicBlock::Create(b.getContext(), "read_P_block"     , current_func);
        auto read_z_block     = llvm::BasicBlock::Create(b.getContext(), "read_z_block"     , current_func);
        auto read_edge_block  = llvm::BasicBlock::Create(b.getContext(), "read_edge_block"  , current_func);
        auto merge_block      = llvm::BasicBlock::Create(b.getContext(), "merge_block"      , current_func);
        auto cross_block      = llvm::BasicBlock::Create(b.getContext(), "cross_boundary"   , current_func);
        auto isCrossing_block = llvm::BasicBlock::Create(b.getContext(), "is_crossing_block", current_func);
        auto is_fist_block    = llvm::BasicBlock::Create(b.getContext(), "is_first_block"   , current_func);

        auto i8Ty = llvm::Type::getInt8Ty(b.getContext());

        auto [do_check_bool, isCross_ptr] = label_func(b, g0, idx);
        b.CreateCondBr(do_check_bool, read_P_block, merge_block);

        b.SetInsertPoint(read_P_block);
            auto p0 = codegen::particle::get(b, g0->doubleVecTy, g0->p0_ptr, idx, "p0");
            auto p1 = codegen::particle::get(b, g0->doubleVecTy, g0->p1_ptr, idx, "p1");

            auto [idx_current, idx_next] = any_edge(b, g0, p0);
            auto comp = b.CreateICmpEQ(idx_next, idx_current, "comp");
        b.CreateCondBr(comp, merge_block, read_z_block);

        b.SetInsertPoint(read_z_block);
            auto [is_active_z, z_thread_id_ext] = is_z_active(b, g0, idx_current, idx_next);
        b.CreateCondBr(is_active_z, read_edge_block, merge_block);

        b.SetInsertPoint(read_edge_block);
            auto current_plus_z_idx = b.CreateAdd(idx_current, z_thread_id_ext, "current_plus_z_idx");
            auto edge_idx_ptr       = b.CreateInBoundsGEP(g0->intTy, g0->wall_table_ptr, current_plus_z_idx, "edge_idx_ptr");
            auto edge_idx           = b.CreateLoad(g0->intTy, edge_idx_ptr, "edge_idx");

            auto [e0, e1] = spatial_virtual_grid::llvm_ir::get_edge_vertices_position(b, g0, edge_idx);

            auto v           = b.CreateFSub(p1, p0, "ray_v");
            auto w           = b.CreateFSub(e1, e0, "wall_w");
            auto D           = codegen::vector::cross_product_2D(b, v, w);
            auto is_parallel = check_parallel_and_vectors(b, g0, D);
        b.CreateCondBr(is_parallel, merge_block, isCrossing_block);

        b.SetInsertPoint(isCrossing_block);
            auto [is_intersecting, t] = isCross(b, g0, e0, p0, v, w, D);
        b.CreateCondBr(is_intersecting, is_fist_block, merge_block);

        b.SetInsertPoint(is_fist_block);
            auto shared_flag_ptr = locker::thread_private_slot_ptr(b, g0->flag_sharedArray, g0->sharedArrayTy, g0->intTy);
            auto is_fist         = locker::try_claim_element(b, shared_flag_ptr, idx);
        b.CreateCondBr(is_fist, cross_block, merge_block);

        b.SetInsertPoint(cross_block);
            b.CreateStore(
                llvm::ConstantInt::get(i8Ty, static_cast<uint8_t>(g0->label)),
                isCross_ptr
            );

            BoundaryAction_struc<T1> ba_struct{&b, g0, idx, edge_idx, p1, v, w, t};
            apply_wrap(ba_struct);
        b.CreateBr(merge_block);

        b.SetInsertPoint(merge_block);
    }

} // namespace codegen::boundary::generics

#endif // CODEGEN_BOUNDARY_GENERICS_H
