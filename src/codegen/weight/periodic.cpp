#ifndef CODEGEN_WEIGHT_PERIODIC_H
#define CODEGEN_WEIGHT_PERIODIC_H

#include "codegen/weight/codegen.h"
#include "loop.h"
#include <vector>

namespace codegen::weight::periodic {

    template<typename T1>
    struct func_struct {
        llvm::Value * periodic_node_pair_ptr;
        llvm::Value * rho_ptr;
        llvm::Type * intTy;
        llvm::Type * doubleTy;
        unsigned int NUM_NODES;
    };

    template <typename T1>
    inline void func1(llvm::IRBuilder<> &b, func_struct<T1> *g, llvm::Value * idx) {
        if (g->NUM_NODES == 0) { return; }

        const auto &DL = b.GetInsertBlock()->getModule()->getDataLayout();
        const llvm::Align int_align = DL.getABITypeAlign(g->intTy);
        const llvm::Align flt_align = DL.getABITypeAlign(g->doubleTy);

        // 以純量 intTy 計算緊密偏移 idx * NUM_NODES，避免非 2 冪次向量 (如 <3 x i64>) 被補齊至 32 bytes
        auto *idx_ext     = b.CreateZExtOrTrunc(idx, g->intTy, "idx_ext");
        auto *stride_val  = llvm::ConstantInt::get(g->intTy, g->NUM_NODES);
        auto *base_offset = b.CreateMul(idx_ext, stride_val, "group_base_offset");
        auto *base_ptr    = b.CreateInBoundsGEP(g->intTy, g->periodic_node_pair_ptr, base_offset, "group_base_ptr");

        std::vector<llvm::Value*> rho_ptr(g->NUM_NODES);
        std::vector<llvm::Value*> rho_val(g->NUM_NODES);

        for (unsigned int i = 0; i < g->NUM_NODES; ++i) {
            auto *lane_idx = llvm::ConstantInt::get(g->intTy, i);
            auto *id_ptr   = b.CreateInBoundsGEP(g->intTy, base_ptr, lane_idx, "id_ptr_" + std::to_string(i));
            auto *node_id  = b.CreateAlignedLoad(g->intTy, id_ptr, int_align, "node_id_" + std::to_string(i));

            rho_ptr[i] = b.CreateInBoundsGEP(g->doubleTy, g->rho_ptr, node_id, "rho_ptr_" + std::to_string(i));
            rho_val[i] = b.CreateAlignedLoad(g->doubleTy, rho_ptr[i], flt_align, "rho_val_" + std::to_string(i));
        }

        llvm::Value* total_sum = rho_val[0];
        for (unsigned int i = 1; i < g->NUM_NODES; ++i) {
            total_sum = b.CreateFAdd(total_sum, rho_val[i], "sum_" + std::to_string(i));
        }

        for (unsigned int i = 0; i < g->NUM_NODES; ++i) {
            b.CreateAlignedStore(total_sum, rho_ptr[i], flt_align);
        }
    }

    template <typename T1>
    inline auto codegen(
        llvm::IRBuilder<> &b,
        auto *func,
        codegen::weight::periodic::vars<T1>* c0,
        unsigned int group_size
    ) {
        using A = codegen::weight::periodic::argOrder;
        func_struct<T1> g {
            .periodic_node_pair_ptr = func->getArg(static_cast<unsigned>(A::PERIODIC_NODE_PAIRS)),
            .rho_ptr                = func->getArg(static_cast<unsigned>(A::RHO)),
            .intTy                  = c0->intTy,
            .doubleTy               = c0->doubleTy,
            .NUM_NODES              = group_size
        };

        loop::vars l00 {
            .b                 = b,
            .N_particle        = c0->particle_N,
            .threads_per_block = c0->threads_per_block,
            .blocks_per_grid   = c0->blocks_per_grid,
            .unroll_N          = c0->unroll_N,
            .kernel_body_func  = [g](llvm::IRBuilder<> &builder, llvm::Value *idx) mutable {
                func1(builder, &g, idx);
            }
        };

        return l00;
    }

    template <typename T1>
    void codegen(vars<T1>* c0) {
        if (!c0->enable) { return; }

        llvm::LLVMContext &ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        std::vector<llvm::Type*> wp_funcInputTys(static_cast<std::size_t>(argOrder::TOTAL), global_memory_ptr(b));
        auto wp_func_ty = llvm::FunctionType::get(b.getVoidTy(), wp_funcInputTys, false);
        auto wp_func = llvm::Function::Create(wp_func_ty, llvm::GlobalValue::ExternalLinkage, c0->func_name, c0->m);
        wp_func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        auto * wp_entry_bb = llvm::BasicBlock::Create(ctx, "entry", wp_func);
        auto l01 = codegen::weight::periodic::codegen<T1>(b, wp_func, c0, c0->group_size);
        loop::codegen(&l01, wp_entry_bb);
        b.CreateRetVoid();
    }

    template void codegen(vars<float>* c0);
    template void codegen(vars<double>* c0);

} // namespace codegen::weight::periodic

#endif // CODEGEN_WEIGHT_PERIODIC_H
