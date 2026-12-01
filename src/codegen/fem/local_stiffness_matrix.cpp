#include <bit>
#include <cstdint>
#include "triangle.h"
#include "codegen/loop/loop.h"
#include "codegen/fem/local_stiffness_matrix.h"

namespace codegen::fem::local_stiffness_matrix {

    inline std::vector<llvm::Value*> cal_gs(
        llvm::IRBuilder<> &b,
        std::vector<llvm::Value*> V,
        llvm::Type * doubleTy,
        const unsigned int vertex_N_per_cell
    ) {
        (void)doubleTy;
        auto f1 = [](llvm::IRBuilder<>& b, llvm::Value* v2, llvm::Value* v3) -> llvm::Value* {
            // 對 vA = [xA, yA], vB = [xB, yB] 計算 [yA - yB, xB - xA]
            int lpad_data[] = {1, 2};
            auto left = b.CreateShuffleVector(v2, v3, lpad_data);

            int rpad_data[] = {3, 0};
            auto right = b.CreateShuffleVector(v2, v3, rpad_data);

            return b.CreateFSub(left, right);
        };

        std::vector<llvm::Value*> g;
        g.reserve(vertex_N_per_cell);
        for (unsigned int i = 0; i < vertex_N_per_cell; ++i) {
            unsigned int j = (i + 1) % vertex_N_per_cell;
            unsigned int k = (i + 2) % vertex_N_per_cell;
            g.push_back(f1(b, V[j], V[k]));
        }

        return g;
    }

    struct func1_struct {
        llvm::Value * cell_ptr;
        llvm::Value * vertices_postion_list_ptr;
        llvm::Value * local_stiffness_matrix_ptr;
        llvm::Type * doubleTy;
        llvm::Type * intTy;
        unsigned int vertex_dim;
        unsigned int vertex_N_per_cell;
        unsigned int batch_size;
    };

    inline void func1(
        llvm::IRBuilder<> &b,
        func1_struct * c0,
        llvm::Value * cell_index
    ) {
        auto vertex_indices = codegen::element::indices(
            b,
            c0->cell_ptr,
            cell_index,
            c0->vertex_N_per_cell,
            c0->intTy
        );

        std::vector<llvm::Value*> V = codegen::triangle::position(
            b,
            vertex_indices,
            c0->vertices_postion_list_ptr,
            c0->doubleTy
        );

        std::vector<llvm::Value*> g_vec3 = cal_gs(b, V, c0->doubleTy, c0->vertex_N_per_cell);

        auto twoS  = triangle::twoTimesArea(b, V[0], V[1], V[2]);
        auto c2    = llvm::ConstantFP::get(c0->doubleTy, 2.0);
        auto FourS = b.CreateFMul(twoS, c2);

        auto FourS_bcast = b.CreateVectorSplat(c0->vertex_dim, FourS, "4S_bcast");

        std::vector<llvm::Value*> g_4S;
        g_4S.reserve(g_vec3.size());
        for (auto &g_i : g_vec3) {
            g_4S.push_back(b.CreateFDiv(g_i, FourS_bcast));
        }

        const int VecSize = codegen::fem::local_stiffness_matrix::cell_local_matrix_stride(c0->vertex_N_per_cell);
        auto Vec10Ty = llvm::FixedVectorType::get(c0->doubleTy, VecSize);
        llvm::Value * K_final = llvm::PoisonValue::get(Vec10Ty);

        for (unsigned int j = 0; j < c0->vertex_N_per_cell; ++j) {
            auto g_j = g_vec3[j];
            for (unsigned int i = 0; i < g_4S.size(); ++i) {
                auto K3_scalar = codegen::vector::dot_product(b, g_j, g_4S[i]);
                auto flat_index = j * g_4S.size() + i;
                auto flat_index_const = llvm::ConstantInt::get(c0->intTy, flat_index);
                K_final = b.CreateInsertElement(K_final, K3_scalar, flat_index_const, "K_final_insert");
            }
        }

        // 尾端第 9 槽位寫入 S / 3 (= 2S * 1/6)，維持與 diag / residual 一致的 stride = 10 佈局
        auto one_sixth = llvm::ConstantFP::get(twoS->getType(), 1.0 / 6.0);
        auto S_over_3  = b.CreateFMul(twoS, one_sixth);
        K_final = b.CreateInsertElement(K_final, S_over_3, static_cast<uint64_t>(VecSize - 1), "K_final_completed");

        auto *cell_idx_ty  = cell_index->getType();
        auto stride_const  = llvm::ConstantInt::get(cell_idx_ty, static_cast<uint64_t>(VecSize));
        auto memory_offset = b.CreateMul(cell_index, stride_const, "cell_offset");
        auto local_K_ptr   = b.CreateInBoundsGEP(c0->doubleTy, c0->local_stiffness_matrix_ptr, memory_offset);

        auto *m = b.GetInsertBlock()->getModule();
        const uint64_t elem_bytes        = m->getDataLayout().getTypeAllocSize(c0->doubleTy);
        const uint64_t cell_stride_bytes = static_cast<uint64_t>(VecSize) * elem_bytes;

        // 計算對任意 cell_index 皆保證成立的最大 2 的冪次對齊（上限為 PTX 16-byte 向量交易寬度）
        auto safe_store_align = [&](int elem_offset) -> llvm::Align {
            const uint64_t offset_bytes = static_cast<uint64_t>(elem_offset) * elem_bytes;
            const uint64_t combined     = uint64_t(16) | cell_stride_bytes | offset_bytes;
            return llvm::Align(uint64_t(1) << std::countr_zero(combined));
        };

        auto poison_vec = llvm::PoisonValue::get(K_final->getType());
        const int batch = static_cast<int>(c0->batch_size);
        const int rest  = VecSize % batch;
        const int batch_end_index = VecSize - rest;

        for (int i = 0; i < batch_end_index; i += batch) {
            std::vector<int> mask(batch);
            for (int m_idx = 0; m_idx < batch; ++m_idx) {
                mask[m_idx] = i + m_idx;
            }
            auto v_batch = b.CreateShuffleVector(K_final, poison_vec, mask, "v10_" + std::to_string(i));
            auto i_val   = llvm::ConstantInt::get(cell_idx_ty, static_cast<uint64_t>(i));
            auto ptr     = b.CreateInBoundsGEP(c0->doubleTy, local_K_ptr, i_val, "ptr_" + std::to_string(i));
            b.CreateAlignedStore(v_batch, ptr, safe_store_align(i));
        }

        if (rest > 0) {
            std::vector<int> mask(rest);
            for (int m_idx = 0; m_idx < rest; ++m_idx) {
                mask[m_idx] = batch_end_index + m_idx;
            }
            auto v_rest   = b.CreateShuffleVector(K_final, poison_vec, mask, "v10_rest");
            auto rest_val = llvm::ConstantInt::get(cell_idx_ty, static_cast<uint64_t>(batch_end_index));
            auto ptr_rest = b.CreateInBoundsGEP(c0->doubleTy, local_K_ptr, rest_val, "ptr_rest");
            b.CreateAlignedStore(v_rest, ptr_rest, safe_store_align(batch_end_index));
        }
    }

    void codegen(vars * c0)
    {
        if (c0->batch_size == 0) { c0->batch_size = 1; }

        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(argOrder::TOTAL), global_memory_ptr(b));
        llvm::FunctionType * funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
        llvm::Function * func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        func1_struct a {
            .cell_ptr                   = func->getArg(static_cast<size_t>(argOrder::CELL_ID)),
            .vertices_postion_list_ptr  = func->getArg(static_cast<size_t>(argOrder::VERTICES_POSITION_LIST)),
            .local_stiffness_matrix_ptr = func->getArg(static_cast<size_t>(argOrder::LOCAL_STIFFNESS_MATRIX)),
            .doubleTy                   = c0->doubleTy,
            .intTy                      = c0->intTy,
            .vertex_dim                 = c0->veritice_dim,
            .vertex_N_per_cell          = c0->veritice_N_per_cell,
            .batch_size                 = c0->batch_size,
        };

        loop::vars l00 {
            .b                 = b,
            .N_particle        = c0->cell_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
                func1(builder, &a, idx);
            }
        };

        auto entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        loop::codegen(&l00, entry_bb);
        b.CreateRetVoid();
    }

} // namespace codegen::fem::local_stiffness_matrix
