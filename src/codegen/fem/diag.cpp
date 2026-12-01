#include "codegen/fem/diag.h"
#include "codegen/fem/local_stiffness_matrix.h"

namespace codegen::fem::diag {

    struct diag_struct {
        llvm::Value * cell_ptr ;
        llvm::Value * global_ggS_ptr ;
        llvm::Value * global_diag_ptr ;
        llvm::Type * doubleType ;
        llvm::Type * cell_elem_ty = nullptr ;
        const llvm::Align alignment ;
    };

    inline void diag (
            llvm::IRBuilder<> &b ,
            diag_struct * c0 ,
            llvm::Value * cell_index,
            auto vertex_N_per_cell){

        auto * cell_idx_ty = cell_index->getType();
        auto * elem_ty = (c0->cell_elem_ty != nullptr) ? c0->cell_elem_ty : cell_idx_ty;

        // 1. 依 elem_ty 彈性載入 cell 的頂點索引向量
        auto vertex_indices = codegen::element::indices(
            b,
            c0->cell_ptr,
            cell_index,
            vertex_N_per_cell,
            elem_ty
        );

        std::vector<llvm::Value*> v;
        v.reserve(vertex_N_per_cell);
        for ( unsigned int i = 0 ; i < vertex_N_per_cell ; ++i ) {
            auto idx_const = llvm::ConstantInt::get(cell_idx_ty, i);
            auto raw_v = b.CreateExtractElement( vertex_indices, idx_const );
            // 統一對齊到 cell_idx_ty（i32 或 i64），避免後續 GEP 索引位元寬度差異
            auto aligned_v = b.CreateZExtOrTrunc(raw_v, cell_idx_ty, "v_idx_" + std::to_string(i));
            v.push_back(aligned_v);
        }

        // 2. 計算每個 cell 在 global_ggS_ptr 中的起始位址（使用共用 stride）
        auto ggS_vec_len = codegen::fem::local_stiffness_matrix::cell_local_matrix_stride(vertex_N_per_cell);
        auto stride_const = llvm::ConstantInt::get(cell_idx_ty, ggS_vec_len);
        auto cell_offset = b.CreateMul(cell_index, stride_const, "ggS_cell_offset");
        auto ggS_cell_base_ptr = b.CreateGEP( c0->doubleType, c0->global_ggS_ptr, cell_offset );

        // 3. 讀取對角線分量並原子累加到 global_diag_ptr
        auto diag_step = vertex_N_per_cell + 1;
        for ( unsigned int i = 0 , j = 0 ; i < vertex_N_per_cell ; ++i , j += diag_step ) {
            auto J = llvm::ConstantInt::get(cell_idx_ty, j);
            auto diag_val_ptr = b.CreateGEP( c0->doubleType, ggS_cell_base_ptr, J );
            auto diag_val = b.CreateLoad( c0->doubleType, diag_val_ptr, "diag_val_" + std::to_string(i) );

            auto global_diag_ptr = b.CreateGEP( c0->doubleType, c0->global_diag_ptr, v[i] );
            b.CreateAtomicRMW (
                llvm::AtomicRMWInst::FAdd,
                global_diag_ptr ,
                diag_val ,
                c0->alignment ,
                llvm::AtomicOrdering::Monotonic
            );
        }
    }

    void codegen( vars * c0 ) {
        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys (static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b)) ;
        auto funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
        auto func = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);
        auto DL = func->getParent()->getDataLayout();

        diag_struct a {
            .cell_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::CELLS)),
            .global_ggS_ptr  = func->getArg(static_cast<unsigned>(ArgOrder::GSS)),
            .global_diag_ptr = func->getArg(static_cast<unsigned>(ArgOrder::DIAG)),
            .doubleType      = c0->doubleType,
            // 若 c0->verticesIdType 已設定就用它，否則傳 nullptr 自動跟隨 cell_idx_ty
            .cell_elem_ty    = c0->verticesIdType,
            .alignment       = DL.getABITypeAlign(c0->doubleType)
        };

        loop::vars l00 {
            .b = b,
            .N_particle        = c0->cell_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
                diag(builder, &a, idx, c0->veritice_N_per_cell);
            }
        };

        auto entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        loop::codegen( &l00 , entry_bb);
        b.CreateRetVoid();
    }
}
