#include "fem/residual.h"
#include "fem/local_stiffness_matrix.h"
#include "toolkit/element.h"
#include "toolkit/vector.h"

namespace codegen::fem::jacobi::residual {

    struct local_var {
        llvm::Type  * doubleType;
        llvm::Type  * verticesIdType;
        unsigned int vertex_N_per_cell;
        mySize_t     free_node_N;
    };

    inline void residual(
        llvm::IRBuilder<> &b,
        local_var * c0,
        llvm::Value * cell_index
    ) {
        auto *func = b.GetInsertBlock()->getParent();
        auto &ctx  = func->getContext();

        using p = codegen::fem::jacobi::residual::GLOBAL_PRT;
        llvm::Value *cell_ptr       = func->getArg(static_cast<unsigned>(p::CELLS));
        llvm::Value *global_phi_ptr = func->getArg(static_cast<unsigned>(p::PHI));
        llvm::Value *global_g_ptr   = func->getArg(static_cast<unsigned>(p::G_PRT));
        llvm::Value *global_r_ptr   = func->getArg(static_cast<unsigned>(p::RES));

        const unsigned int n_verts = c0->vertex_N_per_cell;
        const int g_stride = static_cast<int>(codegen::fem::local_stiffness_matrix::cell_local_matrix_stride(n_verts));
        const int k_len    = static_cast<int>(n_verts * n_verts);

        auto *cell_idx_ty = cell_index->getType();
        auto *phi_vec_ty  = llvm::FixedVectorType::get(c0->doubleType, n_verts);
        auto *k_vec_ty    = llvm::FixedVectorType::get(c0->doubleType, k_len);
        const auto double_align = b.GetInsertBlock()->getModule()->getDataLayout().getABITypeAlign(c0->doubleType);

        // 1. 載入三角形頂點索引並對齊至 cell_idx_ty
        auto vertex_indices = codegen::element::indices(b, cell_ptr, cell_index, n_verts, c0->verticesIdType);
        std::vector<llvm::Value *> v(n_verts);
        for (unsigned int i = 0; i < n_verts; ++i) {
            auto *raw_idx = b.CreateExtractElement(vertex_indices, i);
            v[i] = b.CreateZExtOrTrunc(raw_idx, cell_idx_ty, "v_idx_" + std::to_string(i));
        }

        // 2. 載入三個頂點的 phi 值 (含固定邊界節點的已知電位)
        llvm::Value *phi_vec = llvm::PoisonValue::get(phi_vec_ty);
        for (unsigned int i = 0; i < n_verts; ++i) {
            auto *ptr = b.CreateGEP(c0->doubleType, global_phi_ptr, v[i]);
            auto *val = b.CreateAlignedLoad(c0->doubleType, ptr, double_align, "phi_" + std::to_string(i));
            phi_vec = b.CreateInsertElement(phi_vec, val, i);
        }

        // 3. 載入該 cell 的局部剛度矩陣 (前 n_verts * n_verts 項)
        auto *cell_offset = b.CreateMul(cell_index, llvm::ConstantInt::get(cell_idx_ty, g_stride), "g_cell_offset");
        auto *g_base_ptr  = b.CreateGEP(c0->doubleType, global_g_ptr, cell_offset);
        llvm::Value *k_mat_vec = llvm::PoisonValue::get(k_vec_ty);
        for (int k = 0; k < k_len; ++k) {
            auto *ptr = b.CreateGEP(c0->doubleType, g_base_ptr, b.getInt32(k));
            auto *val = b.CreateAlignedLoad(c0->doubleType, ptr, double_align, "k_" + std::to_string(k));
            k_mat_vec = b.CreateInsertElement(k_mat_vec, val, static_cast<uint64_t>(k));
        }

        // 4. 僅對自由節點 (v[i] < free_node_N) 計算並原子累加 -dot(k_row, phi_vec)
        auto *free_N_val = llvm::ConstantInt::get(cell_idx_ty, static_cast<uint64_t>(c0->free_node_N));
        for (unsigned int i = 0; i < n_verts; ++i) {
            auto *is_free  = b.CreateICmpULT(v[i], free_N_val, "is_free_" + std::to_string(i));
            auto *accum_bb = llvm::BasicBlock::Create(ctx, "res_accum_" + std::to_string(i), func);
            auto *next_bb  = llvm::BasicBlock::Create(ctx, "res_next_" + std::to_string(i), func);
            b.CreateCondBr(is_free, accum_bb, next_bb);

            b.SetInsertPoint(accum_bb);
            std::vector<int> mask(n_verts);
            for (unsigned int k = 0; k < n_verts; ++k) {
                mask[k] = static_cast<int>(i * n_verts + k);
            }
            auto *k_row = b.CreateShuffleVector(k_mat_vec, llvm::PoisonValue::get(k_vec_ty), mask, "k_row");
            auto *K     = codegen::vector::dot_product(b, k_row, phi_vec);
            auto *neg_K = b.CreateFNeg(K, "neg_K_" + std::to_string(i));

            auto *res_ptr = b.CreateGEP(c0->doubleType, global_r_ptr, v[i]);
            b.CreateAtomicRMW(
                llvm::AtomicRMWInst::FAdd,
                res_ptr,
                neg_K,
                double_align,
                llvm::AtomicOrdering::Monotonic
            );
            b.CreateBr(next_bb);

            b.SetInsertPoint(next_bb);
        }
    }

    loop::vars params(llvm::IRBuilder<> &b, vars * c0) {
        local_var a{
            .doubleType        = c0->doubleType,
            .verticesIdType    = c0->verticesIdType,
            .vertex_N_per_cell = c0->veritice_N_per_cell,
            .free_node_N       = c0->free_node_N
        };

        loop::vars l00 {
            .b                 = b,
            .N_particle        = c0->cell_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [a](llvm::IRBuilder<> &builder, llvm::Value *idx) mutable {
                residual(builder, &a, idx);
            }
        };

        return l00;
    }

    void codegen(vars * c0) {
        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys(static_cast<size_t>(GLOBAL_PRT::TOTAL), global_memory_ptr(b));
        auto funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);
        auto func   = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        auto entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        b.SetInsertPoint(entry_bb);

        auto l00 = params(b, c0);
        loop::codegen(&l00);

        b.CreateRetVoid();
    }
}
