#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/select_type.h"
#include <algorithm>
#include <cstddef>
#include <functional>


namespace codegen::loop {

    inline auto xx_gid(llvm::Module * m, vars * c0) {
        const size_t total_xx = static_cast<size_t>(c0->threads_per_block[0]) * c0->blocks_per_grid[0];

        GPUArchitecture local_gpu(m->getTargetTriple().str());
        auto *raw_bid = get_blockId_x(c0->b, local_gpu);
        auto *raw_tid = get_threadId_x(c0->b, local_gpu);
        auto *intTy   = toolkit::select_int_type(c0->b.getContext(), raw_bid, total_xx);

        auto *bid = toolkit::cast_index(c0->b, raw_bid, intTy, "bid_x");
        auto *tid = toolkit::cast_index(c0->b, raw_tid, intTy, "tid_x");

        auto *threads_per_block = llvm::ConstantInt::get(intTy, c0->threads_per_block[0]);
        auto *gid_tmp           = c0->b.CreateMul(bid, threads_per_block);
        auto *gid               = c0->b.CreateAdd(gid_tmp, tid, "global_id");

        return std::make_pair(gid, total_xx);
    }

    inline auto xxz_gid(llvm::Module * m, vars * c0) {
        const size_t total_xxz = static_cast<size_t>(c0->threads_per_block[0])
                               * c0->blocks_per_grid[0]
                               * c0->threads_per_block[2];

        GPUArchitecture local_gpu(m->getTargetTriple().str());
        auto *raw_bid  = get_blockId_x(c0->b, local_gpu);
        auto *raw_tid  = get_threadId_x(c0->b, local_gpu);
        auto *raw_tidz = get_threadId_z(c0->b, local_gpu);
        auto *intTy    = toolkit::select_int_type(c0->b.getContext(), raw_bid, total_xxz);

        auto *bid  = toolkit::cast_index(c0->b, raw_bid,  intTy, "bid_x");
        auto *tid  = toolkit::cast_index(c0->b, raw_tid,  intTy, "tid_x");
        auto *tidz = toolkit::cast_index(c0->b, raw_tidz, intTy, "tid_z");

        auto *threads_per_block = llvm::ConstantInt::get(intTy, c0->threads_per_block[0]);
        auto *threads_z_val     = llvm::ConstantInt::get(intTy, c0->threads_per_block[2]);

        auto *bid_bdz      = c0->b.CreateMul(bid, threads_z_val);
        auto *bid_bdz_tidz = c0->b.CreateAdd(bid_bdz, tidz);
        auto *gid_tmp      = c0->b.CreateMul(bid_bdz_tidz, threads_per_block);
        auto *gid          = c0->b.CreateAdd(gid_tmp, tid, "global_id");

        return std::make_pair(gid, total_xxz);
    }

    inline llvm::PHINode* default_loop_builder(
        llvm::IRBuilder<> &b,
        func2Ty kernel_body_func,
        llvm::Value * N_end,
        llvm::Value * start_index,
        llvm::Value * stride
    ) {
        auto &ctx   = b.GetInsertBlock()->getContext();
        auto func   = b.GetInsertBlock()->getParent();
        auto L_PRED = b.GetInsertBlock();

        auto L_COND = llvm::BasicBlock::Create(ctx, "cond", func);
        auto L_BODY = llvm::BasicBlock::Create(ctx, "body", func);
        auto L_NEXT = llvm::BasicBlock::Create(ctx, "next", func);

        b.CreateBr(L_COND);
        b.SetInsertPoint(L_COND);
        auto indexType     = start_index->getType();
        auto current_index = b.CreatePHI(indexType, 2, "loop_index");

        auto loop_cond = b.CreateICmpULT(current_index, N_end, "is_valid_loop_index");
        b.CreateCondBr(loop_cond, L_BODY, L_NEXT);

        b.SetInsertPoint(L_BODY);
        kernel_body_func(b, current_index);
        auto current_body_end = b.GetInsertBlock();
        auto updated_index    = b.CreateAdd(current_index, stride, "next_loop_index");
        b.CreateBr(L_COND);

        current_index->addIncoming(start_index, L_PRED);
        current_index->addIncoming(updated_index, current_body_end);

        b.SetInsertPoint(L_NEXT);
        return current_index;
    }

    // 區塊對齊同步迴圈：確保同一 Block 內所有 Warp 執行完全相同的迭代次數，安全執行 bar.sync
    inline void aligned_sync_loop_builder(
        llvm::IRBuilder<> &b,
        func2Ty kernel_body_func,
        llvm::Value * N_particle_val,
        llvm::Value * N_aligned_val,
        llvm::Value * start_index,
        llvm::Value * stride
    ) {
        auto &ctx    = b.GetInsertBlock()->getContext();
        auto *func   = b.GetInsertBlock()->getParent();
        auto *L_PRED = b.GetInsertBlock();

        auto *L_COND   = llvm::BasicBlock::Create(ctx, "sync_cond", func);
        auto *L_BODY   = llvm::BasicBlock::Create(ctx, "sync_body", func);
        auto *L_ACTIVE = llvm::BasicBlock::Create(ctx, "sync_active", func);
        auto *L_SYNC   = llvm::BasicBlock::Create(ctx, "sync_barrier", func);
        auto *L_NEXT   = llvm::BasicBlock::Create(ctx, "sync_next", func);

        b.CreateBr(L_COND);

        b.SetInsertPoint(L_COND);
        auto *indexType     = start_index->getType();
        auto *current_index = b.CreatePHI(indexType, 2, "loop_index");
        auto *loop_cond     = b.CreateICmpULT(current_index, N_aligned_val, "is_in_aligned_bound");
        b.CreateCondBr(loop_cond, L_BODY, L_NEXT);

        b.SetInsertPoint(L_BODY);
        auto *is_active = b.CreateICmpULT(current_index, N_particle_val, "is_valid_particle");
        b.CreateCondBr(is_active, L_ACTIVE, L_SYNC);

        b.SetInsertPoint(L_ACTIVE);
        kernel_body_func(b, current_index);
        b.CreateBr(L_SYNC);

        b.SetInsertPoint(L_SYNC);
        create_block_barrier(b);
        auto *sync_end_bb   = b.GetInsertBlock();
        auto *updated_index = b.CreateAdd(current_index, stride, "next_loop_index");
        b.CreateBr(L_COND);

        current_index->addIncoming(start_index, L_PRED);
        current_index->addIncoming(updated_index, sync_end_bb);

        b.SetInsertPoint(L_NEXT);
    }

    codegen_paramters_struct parameters(vars * c0) {
        llvm::LLVMContext &ctx = c0->b.getContext();
        auto * bb   = c0->b.GetInsertBlock();
        auto * func = bb->getParent();
        auto * m    = func->getParent();

        auto [gid_raw, stride_host] = (c0->threads_per_block[2] > 1)
            ? xxz_gid(m, c0)
            : xx_gid(m, c0);

        const size_t block_x   = std::max<size_t>(1, c0->threads_per_block[0]);
        const size_t aligned_N = ((c0->N_particle + block_x - 1) / block_x) * block_x;

        const myUint unroll_N      = (c0->unroll_N == 0) ? 1u : c0->unroll_N;
        const size_t unroll_factor = c0->sync_per_iter ? 1 : static_cast<size_t>(unroll_N);
        const size_t max_step      = (stride_host > UINT64_MAX / unroll_factor)
            ? UINT64_MAX
            : (stride_host * unroll_factor);

        const size_t upper_limit = c0->sync_per_iter ? aligned_N : c0->N_particle;
        const size_t max_bound   = (upper_limit > UINT64_MAX - max_step)
            ? UINT64_MAX
            : (upper_limit + max_step);

        llvm::Type * indexType = toolkit::select_int_type(ctx, gid_raw, max_bound);

        llvm::Value * gid = toolkit::cast_index(c0->b, gid_raw, indexType, "global_id");

        // unroll_N == 1 時主迴圈已精準涵蓋 [0, N_particle)，無需重複生成第二份 Remainder 迴圈 IR
        const bool needs_rest = (unroll_N > 1);
        auto N_particle_val   = llvm::ConstantInt::get(indexType, static_cast<uint64_t>(c0->N_particle));

        auto stride            = llvm::ConstantInt::get(indexType, static_cast<uint64_t>(stride_host));
        auto unroll_N_val      = llvm::ConstantInt::get(indexType, static_cast<uint64_t>(unroll_N));
        auto chunk_stride      = c0->b.CreateMul(stride, unroll_N_val, "chunk_stride");
        auto unroll_minus_one  = llvm::ConstantInt::get(indexType, static_cast<uint64_t>(unroll_N - 1));
        auto max_unroll_offset = c0->b.CreateMul(stride, unroll_minus_one);

        auto cmp_safe      = c0->b.CreateICmpUGT(N_particle_val, max_unroll_offset);
        auto sub_val       = c0->b.CreateSub(N_particle_val, max_unroll_offset);
        auto zero_val      = llvm::ConstantInt::get(indexType, 0);
        auto safe_main_end = c0->b.CreateSelect(cmp_safe, sub_val, zero_val, "safe_main_N_end");

        return codegen_paramters_struct{
            gid,
            stride,
            indexType,
            N_particle_val,
            safe_main_end,
            chunk_stride,
            needs_rest,
            unroll_N,
        };
    }

    void codegen(vars * c0) {
        auto a = parameters(c0);

        if (c0->prologue_func) { c0->prologue_func(c0->b); }

        if (c0->sync_per_iter) {
            const size_t block_x   = std::max<size_t>(1, c0->threads_per_block[0]);
            const size_t aligned_N = ((c0->N_particle + block_x - 1) / block_x) * block_x;
            auto *N_aligned_val    = llvm::ConstantInt::get(a.indexType, static_cast<uint64_t>(aligned_N));

            aligned_sync_loop_builder(
                c0->b,
                c0->kernel_body_func,
                a.N_particle_val,
                N_aligned_val,
                a.gid,
                a.stride
            );
        } else {
            auto main_body_func_lambda = unroll_func(a.stride, a.indexType, a.unroll_N, c0->kernel_body_func);

            auto main_end_phi = default_loop_builder(
                c0->b,
                main_body_func_lambda,
                a.safe_main_end,
                a.gid,
                a.chunk_stride
            );

            if (a.needs_rest) {
                default_loop_builder(
                    c0->b,
                    c0->kernel_body_func,
                    a.N_particle_val,
                    main_end_phi,
                    a.stride
                );
            }
        }

        if (c0->epilogue_func) { c0->epilogue_func(c0->b); }
    }

    void codegen(vars * c0, llvm::BasicBlock * L_ENTRY) {
        c0->b.SetInsertPoint(L_ENTRY);
        codegen(c0);
    }

} // namespace codegen::loop
