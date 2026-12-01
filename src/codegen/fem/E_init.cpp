#include "codegen/fem/E_init.h"
#include "toolkit/element.h"
#include "toolkit/triangle.h"
#include "loop.h"
#include <cassert>

namespace codegen::fem::E::init {

    struct E_init_struct {
        llvm::Value * global_cell_ptr;
        llvm::Value * global_v_position_ptr;
        llvm::Value * global_e_v01y02_ptr;
        llvm::Type  * doubleType;
        llvm::Type  * verticesIdType;
    };

    inline void cell_E_init(
        llvm::IRBuilder<> &b,
        E_init_struct * c0,
        llvm::Value * cell_index,
        auto vertex_N_per_cell,
        auto vertex_dim
    ) {
        assert(vertex_dim == 2 && vertex_N_per_cell == 3 && "cell_E_init assumes 2D triangle elements");

        const auto vec4Length = vertex_dim * 2;
        auto *vec4Ty = llvm::FixedVectorType::get(c0->doubleType, vec4Length);
        const auto &DL = b.GetInsertBlock()->getModule()->getDataLayout();
        const llvm::Align align_v4 = DL.getABITypeAlign(vec4Ty);

        // 1. 載入三角形頂點座標並計算邊差向量 V01 = V0 - V1, V02 = V0 - V2
        auto vertex_indices = codegen::element::indices(
            b, c0->global_cell_ptr, cell_index, vertex_N_per_cell, c0->verticesIdType
        );
        auto V   = codegen::triangle::position(b, vertex_indices, c0->global_v_position_ptr, c0->doubleType);
        auto V01 = b.CreateFSub(V[0], V[1], "V01_diff");
        auto V02 = b.CreateFSub(V[0], V[2], "V02_diff");

        // 2. 預計算帶號行列式 det = x01 * y02 - y01 * x02 與其倒數 1.0 / det
        auto *det     = codegen::vector::cross_product_2D(b, V01, V02);
        auto *one_fp  = llvm::ConstantFP::get(c0->doubleType, 1.0);
        auto *inv_det = b.CreateFDiv(one_fp, det, "inv_signed_det");

        // 3. 儲存預縮放向量 [x01/det, y01/det, x02/det, y02/det]，讓主迴圈 E_func 完全免除除法
        const int pad_data[] = {0, 1, 2, 3};
        auto *V01V02        = b.CreateShuffleVector(V01, V02, pad_data, "v01v02");
        auto *inv_det_vec4  = b.CreateVectorSplat(vec4Length, inv_det, "inv_det_vec4");
        auto *scaled_V01V02 = b.CreateFMul(V01V02, inv_det_vec4, "scaled_v01v02");

        auto *E_init_ptr = b.CreateGEP(vec4Ty, c0->global_e_v01y02_ptr, cell_index, "E_init_ptr");
        b.CreateAlignedStore(scaled_V01V02, E_init_ptr, align_v4);
    }

    void codegen(vars * c0) {
        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
        auto *funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
        auto *func   = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        E_init_struct a{
            .global_cell_ptr       = func->getArg(static_cast<unsigned>(ArgOrder::CELLS)),
            .global_v_position_ptr = func->getArg(static_cast<unsigned>(ArgOrder::V_POS)),
            .global_e_v01y02_ptr   = func->getArg(static_cast<unsigned>(ArgOrder::V01V02)),
            .doubleType            = c0->doubleType,
            .verticesIdType        = c0->verticesIdType
        };

        loop::vars l00{
            .b                 = b,
            .N_particle        = c0->cell_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
                cell_E_init(builder, &a, idx, c0->veritice_N_per_cell, c0->veritice_dim);
            }
        };

        auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        loop::codegen(&l00, entry_bb);
        b.CreateRetVoid();
    }

} // namespace codegen::fem::E::init
