#include "codegen/fem/E.h"
#include "toolkit/element.h"
#include "loop.h"
#include <cassert>
#include <string>

namespace codegen::fem::E {

    struct E_struct {
        llvm::Value * global_cell_ptr;
        llvm::Value * global_node_phi;
        llvm::Value * global_e_v01y02_ptr;
        llvm::Value * global_E_ptr;
        llvm::Type  * doubleType;
        llvm::Type  * verticesIdType;
        unsigned int vertex_N_per_cell;
        unsigned int vertex_dim;
    };

    inline void cell_E(llvm::IRBuilder<> &b, E_struct * c0, llvm::Value * cell_index) {
        assert(c0->vertex_dim == 2 && c0->vertex_N_per_cell == 3 && "cell_E assumes 2D triangle elements");

        auto *cell_idx_ty = cell_index->getType();
        auto *vec2Ty      = llvm::FixedVectorType::get(c0->doubleType, 2);
        auto *vec4Ty      = llvm::FixedVectorType::get(c0->doubleType, 4);

        const auto &DL = b.GetInsertBlock()->getModule()->getDataLayout();
        const llvm::Align align_d  = DL.getABITypeAlign(c0->doubleType);
        const llvm::Align align_v2 = DL.getABITypeAlign(vec2Ty);
        const llvm::Align align_v4 = DL.getABITypeAlign(vec4Ty);

        auto vertex_indices = codegen::element::indices(
            b, c0->global_cell_ptr, cell_index, c0->vertex_N_per_cell, c0->verticesIdType
        );

        // 1. 載入 E_init 預先除以帶號 det 的幾何向量: [x01/det, y01/det, x02/det, y02/det]
        auto *V01V02_ptr = b.CreateGEP(vec4Ty, c0->global_e_v01y02_ptr, cell_index, "V01V02_ptr");
        auto *V01V02_val = b.CreateAlignedLoad(vec4Ty, V01V02_ptr, align_v4, "scaled_V01V02");

        // 2. 載入三角形三個頂點的電位 phi
        auto load_phi = [&](unsigned lane) -> llvm::Value * {
            auto *raw_v_idx = b.CreateExtractElement(vertex_indices, lane, "raw_v_idx_" + std::to_string(lane));
            auto *v_idx     = b.CreateZExtOrTrunc(raw_v_idx, cell_idx_ty, "v_idx_" + std::to_string(lane));
            auto *p_ptr     = b.CreateGEP(c0->doubleType, c0->global_node_phi, v_idx, "phi_ptr_" + std::to_string(lane));
            return b.CreateAlignedLoad(c0->doubleType, p_ptr, align_d, "phi_" + std::to_string(lane));
        };

        auto *phi0 = load_phi(0);
        auto *phi1 = load_phi(1);
        auto *phi2 = load_phi(2);

        // 3. 廣播電位差 <4 x T1> = [dphi02, dphi02, dphi01, dphi01]
        auto *dphi02 = b.CreateFSub(phi0, phi2, "dphi02");
        auto *dphi01 = b.CreateFSub(phi0, phi1, "dphi01");

        llvm::Value *dphi2 = llvm::PoisonValue::get(vec2Ty);
        dphi2 = b.CreateInsertElement(dphi2, dphi02, uint64_t(0), "dphi2_0");
        dphi2 = b.CreateInsertElement(dphi2, dphi01, uint64_t(1), "dphi2_1");

        const int splat4_mask[4] = {0, 0, 1, 1};
        auto *dphi4 = b.CreateShuffleVector(dphi2, llvm::PoisonValue::get(vec2Ty), splat4_mask, "dphi4");

        // 4. 純乘減計算 E = -grad(phi)（無任何除法）:
        //    prod4 = [dphi02*(x01/det), dphi02*(y01/det), dphi01*(x02/det), dphi01*(y02/det)]
        //    Ex = prod4[1] - prod4[3]
        //    Ey = prod4[2] - prod4[0]
        auto *prod4 = b.CreateFMul(dphi4, V01V02_val, "prod4");

        const int mask_lhs[2] = {1, 2};
        const int mask_rhs[2] = {3, 0};
        auto *vec4Poison = llvm::PoisonValue::get(vec4Ty);
        auto *lhs_vec    = b.CreateShuffleVector(prod4, vec4Poison, mask_lhs, "E_lhs");
        auto *rhs_vec    = b.CreateShuffleVector(prod4, vec4Poison, mask_rhs, "E_rhs");
        auto *E          = b.CreateFSub(lhs_vec, rhs_vec, "E_vec");

        auto *E_ptr = b.CreateGEP(vec2Ty, c0->global_E_ptr, cell_index, "E_ptr");
        b.CreateAlignedStore(E, E_ptr, align_v2);
    }

    void codegen(vars * c0) {
        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
        auto *funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
        auto *func   = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, &c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        E_struct a{
            .global_cell_ptr     = func->getArg(static_cast<unsigned>(ArgOrder::CELLS)),
            .global_node_phi     = func->getArg(static_cast<unsigned>(ArgOrder::NODE_PHI)),
            .global_e_v01y02_ptr = func->getArg(static_cast<unsigned>(ArgOrder::V01V02)),
            .global_E_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::CELL_E)),
            .doubleType          = c0->doubleType,
            .verticesIdType      = c0->verticesIdType,
            .vertex_N_per_cell   = c0->veritice_N_per_cell,
            .vertex_dim          = c0->veritice_dim
        };

        loop::vars l00{
            .b                 = b,
            .N_particle        = c0->cell_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
                cell_E(builder, &a, idx);
            }
        };

        auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        loop::codegen(&l00, entry_bb);
        b.CreateRetVoid();
    }

} // namespace codegen::fem::E
