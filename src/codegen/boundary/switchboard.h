#ifndef GRID_BOUNDARY_SWITCHBOARD_CODEGEN_H
#define GRID_BOUNDARY_SWITCHBOARD_CODEGEN_H

#include <type_traits>
#include <vector>
#include <llvm/Support/MathExtras.h>
#include "llvm/llvm_ir.h"
#include "api.h"
#include "generics.h"
#include "init.h"

namespace codegen::boundary::generics {

    template <typename T1>
    using codegen_kernel = codegen::boundary::generics::InitWrap<T1>;

    // 透過 ArgOrderEnum 自動適配 Periodic 與 Rebounce 不同的輸入參數，並共用相同的生成流程
    template <typename ArgOrderEnum, typename T1, typename KernelFunc>
    inline void switchboard(
        codegen::boundary::vars<T1>* c0,
        const std::string& func_name,
        KernelFunc&& kernel_func
    ) {
        llvm::LLVMContext& ctx = c0->m.getContext();
        llvm::IRBuilder<> b(ctx);

        constexpr std::size_t num_args = static_cast<std::size_t>(ArgOrderEnum::TOTAL);
        std::vector<llvm::Type*> funcInputTys(num_args, global_memory_ptr(b));

        auto* funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);
        auto* func   = llvm::Function::Create(funcTy, llvm::GlobalValue::ExternalLinkage, func_name, c0->m);
        func->setCallingConv(llvm::CallingConv::PTX_Kernel);

        // Shared memory per block (X threads)
        auto block_x_threads = c0->threads_per_block[0];
        auto [flag_sharedArray, sharedArrayTy] = locker::init_shared_flag(
            c0->m, b, block_x_threads, c0->flagTy
        );

        func_wall_struct<T1> g {
            .p0_ptr              = func->getArg(static_cast<unsigned>(ArgOrderEnum::P_X0)),
            .p1_ptr              = func->getArg(static_cast<unsigned>(ArgOrderEnum::P_X1)),
            .v0_ptr              = nullptr,
            .wall_index_ptr      = func->getArg(static_cast<unsigned>(ArgOrderEnum::WALL_INDEX)),
            .wall_table_ptr      = func->getArg(static_cast<unsigned>(ArgOrderEnum::WALL_TABLE)),
            .doubleTy            = c0->doubleTy,
            .doubleVecTy         = llvm::FixedVectorType::get(c0->doubleTy, c0->dim),
            .intTy               = c0->intTy,
            .config              = c0->config,
            .edge_hash_table_max = llvm::ConstantInt::get(c0->intTy, static_cast<uint64_t>(c0->edge_hash_table_max)),
            .dim                 = llvm::ConstantInt::get(c0->intTy, static_cast<uint64_t>(c0->dim)),
            .shift_table_ptr     = nullptr,
            .edge_list_ptr       = func->getArg(static_cast<unsigned>(ArgOrderEnum::EDGE_LIST)),
            .node_list_ptr       = func->getArg(static_cast<unsigned>(ArgOrderEnum::NODE_LIST)),
            .P_is_cross_ptr      = func->getArg(static_cast<unsigned>(ArgOrderEnum::P_IS_CROSS)),
            .label               = c0->label,
            .flag_sharedArray    = flag_sharedArray,
            .sharedArrayTy       = sharedArrayTy,
            .threads_per_block_0 = c0->threads_per_block[0]
        };

        // 編譯期自動分辨 Periodic (含 SHIFT_TABLE) 與 Rebounce (含 P_V0)
        if constexpr (std::is_same_v<ArgOrderEnum, codegen::boundary::periodic::argOrder>) {
            g.shift_table_ptr = func->getArg(static_cast<unsigned>(ArgOrderEnum::SHIFT_TABLE));
        } else if constexpr (std::is_same_v<ArgOrderEnum, codegen::boundary::rebounce::argOrder>) {
            g.v0_ptr = func->getArg(static_cast<unsigned>(ArgOrderEnum::P_V0));
        }

        loop::vars l00 = kernel_func(b, func, c0, &g);
        l00.sync_per_iter = true;

        l00.prologue_func = [&](llvm::IRBuilder<>& builder) {
            auto slot_ptr = locker::thread_private_slot_ptr(builder, g.flag_sharedArray, g.sharedArrayTy, g.intTy);
            locker::zero_shared_flag(builder, slot_ptr, g.sharedArrayTy->getElementType());
        };

        auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
        loop::codegen(&l00, entry_bb);
        b.CreateRetVoid();

        // 統一在此註冊 PTX Kernel Metadata，外部無需重複呼叫
        api::gpu_meta_data(c0->m, func_name, c0->threads_per_block);
    }

} // namespace codegen::boundary::generics

#endif // GRID_BOUNDARY_SWITCHBOARD_CODEGEN_H
