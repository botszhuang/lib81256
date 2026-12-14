#ifndef CODEGEN_WEIGHT_WEIGHT_H
#define CODEGEN_WEIGHT_WEIGHT_H

#include <format>
#include "codegen/weight/codegen.h"
#include "codegen/toolkit/toolkit.h"
#include "hash_table/csr_generics.h"
#include "loop.h"
#include "toolkit/locker.h"

namespace codegen::weight {

    template<typename T1>
    struct func_struct {
        llvm::Value * p1_ptr;
        llvm::Value * q_ptr;
        llvm::Value * table_ptr;
        llvm::Value * index_ptr;
        llvm::Value * cells_ptr;
        llvm::Value * nodes_ptr;
        llvm::Value * rho_ptr;
        llvm::Type * intTy;
        llvm::Type * doubleTy;
        llvm::Type * doubleVecTy;
        spatial_virtual_grid::vGridConfig<T1> config;
        T1 in_cell_eps;

        // locker
        llvm::Value * flag_sharedArray;
        llvm::ArrayType * sharedArrayTy;
        unsigned int threads_per_block_0;
    };

    inline llvm::Value * is_inside_triangle (
        llvm::IRBuilder<>& b,
        llvm::Value * ABC ,
        llvm::Value * a012 ,
        auto epsilon_number
    ) {
        // inside : | ABC - a012 | / ABC < epsilon
        auto dA_a = b.CreateFSub ( ABC , a012 ) ;
        auto dA_norm = b.CreateFDiv ( dA_a , ABC ,"dA" ) ;
        auto fabs_dA = b.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, dA_norm );
        auto epsilon = llvm::ConstantFP::get(ABC->getType(), epsilon_number);

        return b.CreateFCmpOLT(fabs_dA, epsilon, "is_inside_triangle");
    }

    template<typename T1>
    inline auto check_in_range(llvm::IRBuilder<> &b, llvm::Value * p1, func_struct<T1> *g) {
        auto m = b.GetInsertBlock()->getModule();
        GPUArchitecture gpu(m->getTargetTriple().str());

        auto p1_grid_index = spatial_virtual_grid::llvm_ir::compute_grid_index(b, p1, g->config, g->doubleTy, g->intTy);

        auto raw_thread_id_z = get_threadId_z(b, gpu);
        auto z_ext = ( raw_thread_id_z->getType() == g->intTy ) ? raw_thread_id_z : b.CreateZExtOrTrunc(raw_thread_id_z, g->intTy, "z_ext");

        const auto &DL = m->getDataLayout();
        auto intVec2 = llvm::FixedVectorType::get(g->intTy, 2);
        auto index_gep = b.CreateInBoundsGEP(g->intTy, g->index_ptr, p1_grid_index, "index_ptr");
        auto index_vec = b.CreateAlignedLoad(intVec2, index_gep, DL.getABITypeAlign(g->intTy), "base_idx_vec");

        auto idx_current = b.CreateExtractElement(index_vec, b.getInt32(0), "idx_current");
        auto idx_next    = b.CreateExtractElement(index_vec, b.getInt32(1), "idx_next");

        auto index_idx_ext_z = b.CreateAdd(idx_current, z_ext, "h_list_index");
        auto in_range_cmp = b.CreateICmpULT(index_idx_ext_z, idx_next, "in_range");

        return std::make_tuple(in_range_cmp, index_idx_ext_z);
    }

    template<typename T1>
    inline auto get_cell_id(llvm::IRBuilder<> &b, llvm::Value * index_idx_ext_z, func_struct<T1> *g) {
        auto cell_id_ptr = b.CreateGEP(g->intTy, g->table_ptr, index_idx_ext_z, "cell_id_ptr");
        llvm::Value * cell_id = b.CreateLoad(g->intTy, cell_id_ptr, "cell_id");
        return cell_id;
    }

    inline auto is_particle_in_cell(
        llvm::IRBuilder<> &b,
        llvm::Value * p1,
        llvm::Value * element_id,
        llvm::Value * cells_ptr,
        llvm::Value * nodes_ptr,
        llvm::Type * doubleTy,
        llvm::Type * intTy,
        double epsilon_number = 1.0e-6
    ) {
        auto vertex_indices = codegen::triangle::indices(b, cells_ptr, element_id, intTy);
        auto A = codegen::triangle::position(b, vertex_indices, nodes_ptr, doubleTy);

        auto a0 = triangle::twoTimesArea(b, p1, A[1], A[2]);
        auto a1 = triangle::twoTimesArea(b, p1, A[2], A[0]);
        auto a2 = triangle::twoTimesArea(b, p1, A[0], A[1]);
        auto ABC = triangle::twoTimesArea(b, A[0], A[1], A[2]);

        auto a012 = sum_3_vars(b, a0, a1, a2);
        auto is_in_cell = is_inside_triangle(b, ABC, a012, epsilon_number);

        auto b0 = b.CreateFDiv(a0, a012, "b0");
        auto b1 = b.CreateFDiv(a1, a012, "b1");
        auto b2 = b.CreateFDiv(a2, a012, "b2");

        return std::make_tuple(is_in_cell, vertex_indices, b0, b1, b2);
    }

    template<typename T1>
    inline void gather_rho_func(
        llvm::IRBuilder<> &b,
        func_struct<T1> *g,
        llvm::Value * idx,
        llvm::Value * vertex_indices,
        llvm::Value * b0,
        llvm::Value * b1,
        llvm::Value * b2,
        llvm::MaybeAlign alignment
    ) {
        llvm::Value * q_ptr = b.CreateGEP(g->doubleTy, g->q_ptr, idx, "q_ptr");
        llvm::Value * q_val = b.CreateLoad(g->doubleTy, q_ptr, "q[i]");

        auto calculate_rho = [&](llvm::Value * b_i, llvm::Value * q, unsigned int i) -> llvm::Value * {
            std::string tag = std::format("rho[{}]", i);
            return b.CreateFMul(q, b_i, tag);
        };

        auto atomic_add_rho_back_to_global_mem = [&](llvm::Value * rho_val, unsigned int i) {
            llvm::Value * v_index = b.CreateExtractElement(vertex_indices, b.getInt32(i), "v_index_" + std::to_string(i));
            llvm::Value * v_rho_ptr = b.CreateGEP(g->doubleTy, g->rho_ptr, v_index, "rho_ptr");
            b.CreateAtomicRMW(
                llvm::AtomicRMWInst::FAdd,
                v_rho_ptr,
                rho_val,
                alignment,
                llvm::AtomicOrdering::Monotonic
            );
        };

        llvm::Value * rho_0 = calculate_rho(b0, q_val, 0);
        llvm::Value * rho_1 = calculate_rho(b1, q_val, 1);
        llvm::Value * rho_2 = calculate_rho(b2, q_val, 2);

        atomic_add_rho_back_to_global_mem(rho_0, 0);
        atomic_add_rho_back_to_global_mem(rho_1, 1);
        atomic_add_rho_back_to_global_mem(rho_2, 2);
    }

    template <typename T1>
    inline void func1(llvm::IRBuilder<> &b, func_struct<T1> *g, llvm::Value * idx) {
        auto &ctx = b.getContext();
        auto current_func = b.GetInsertBlock()->getParent();
        auto m = current_func->getParent();

        llvm::BasicBlock * is_in_range_bb = llvm::BasicBlock::Create(ctx, "is_in_range", current_func);
        llvm::BasicBlock * is_first_bb    = llvm::BasicBlock::Create(ctx, "is_first", current_func);
        llvm::BasicBlock * gather_rho_bb  = llvm::BasicBlock::Create(ctx, "p_in_cell", current_func);
        llvm::BasicBlock * merge_bb       = llvm::BasicBlock::Create(ctx, "merge", current_func);

        auto p1 = codegen::particle::get(b, g->doubleVecTy, g->p1_ptr, idx, "p1");
        auto [in_range_val, index_idx_ext_z] = check_in_range(b, p1, g);
        b.CreateCondBr(in_range_val, is_in_range_bb, merge_bb);

        b.SetInsertPoint(is_in_range_bb);
            auto cell_id = get_cell_id(b, index_idx_ext_z, g);
            auto [is_p_in_cell, vertex_indices, b0, b1, b2] = is_particle_in_cell(
                b, p1, cell_id, g->cells_ptr, g->nodes_ptr, g->doubleTy, g->intTy, static_cast<double>(g->in_cell_eps)
            );
            b.CreateCondBr(is_p_in_cell, is_first_bb, merge_bb);

        b.SetInsertPoint(is_first_bb);
            auto shared_flag_ptr = locker::thread_private_slot_ptr(
                b, g->flag_sharedArray, g->sharedArrayTy, g->intTy
            );
            auto is_first = locker::try_claim_element(
                b, shared_flag_ptr, idx, g->sharedArrayTy->getElementType()
            );
            b.CreateCondBr(is_first, gather_rho_bb, merge_bb);

        b.SetInsertPoint(gather_rho_bb);
            llvm::MaybeAlign alignment = m->getDataLayout().getABITypeAlign(g->doubleTy);
            gather_rho_func(b, g, idx, vertex_indices, b0, b1, b2, alignment);
            b.CreateBr(merge_bb);

        b.SetInsertPoint(merge_bb);
    }

    template <typename T1>
    inline auto weight_codegen(llvm::IRBuilder<> &b, llvm::Function *func, vars<T1>* c0) {
        using A = argOrder;

        auto block_x_threads = c0->threads_per_block[0];
        auto [flag_sharedArray, sharedArrayTy] = locker::init_shared_flag(
            c0->m, b, block_x_threads, c0->flagTy
        );

        func_struct<T1> g {
            .p1_ptr              = func->getArg(static_cast<unsigned>(A::P_X1)),
            .q_ptr               = func->getArg(static_cast<unsigned>(A::P_Charge)),
            .table_ptr           = func->getArg(static_cast<unsigned>(A::CSR_TABLE)),
            .index_ptr           = func->getArg(static_cast<unsigned>(A::CSR_INDEX)),
            .cells_ptr           = func->getArg(static_cast<unsigned>(A::CELLS)),
            .nodes_ptr           = func->getArg(static_cast<unsigned>(A::NODES)),
            .rho_ptr             = func->getArg(static_cast<unsigned>(A::RHO)),
            .intTy               = c0->intTy,
            .doubleTy            = c0->doubleTy,
            .doubleVecTy         = llvm::FixedVectorType::get(c0->doubleTy, 2),
            .config              = c0->config,
            .in_cell_eps         = c0->in_cell_eps,
            .flag_sharedArray    = flag_sharedArray,
            .sharedArrayTy       = sharedArrayTy,
            .threads_per_block_0 = c0->threads_per_block[0]
        };

        auto l_threads = c0->threads_per_block;
        l_threads[2] = 1;

        loop::vars l00 {
            .b = b,
            .N_particle = c0->particle_N,
            .threads_per_block = l_threads,
            .blocks_per_grid = c0->blocks_per_grid,
            .unroll_N = c0->unroll_N,
            .kernel_body_func = [g](llvm::IRBuilder<> &builder, llvm::Value *idx) mutable {
                func1(builder, &g, idx);
            },
            .prologue_func = [g](llvm::IRBuilder<> &builder) {
                auto slot_ptr = locker::thread_private_slot_ptr(builder, g.flag_sharedArray, g.sharedArrayTy, g.intTy);
                locker::zero_shared_flag(builder, slot_ptr, g.sharedArrayTy->getElementType());
            },
            .sync_per_iter = true
        };

        return l00;
    }

} // namespace codegen::weight

#endif // CODEGEN_WEIGHT_WEIGHT_H
    