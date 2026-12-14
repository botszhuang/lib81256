#ifndef LOOP_H
#define LOOP_H

#include <array>
#include <cstddef>
#include <cstdint>
#include "llvm_ir.h"
#include "type_macro.h"
#include "unroll.h"

namespace codegen::loop {

    struct vars {
        llvm::IRBuilder<> &b;
        mySize_t N_particle;
        std::array<myUint, 3> threads_per_block = {1, 1, 1};
        std::array<myUint, 3> blocks_per_grid   = {1, 1, 1};
        myUint unroll_N = 1;
        std::function<void(llvm::IRBuilder<> &, llvm::Value *)> kernel_body_func;
        uint32_t vecter_width = 1;
        std::function<void(llvm::IRBuilder<> &)> prologue_func = nullptr;
        std::function<void(llvm::IRBuilder<> &)> epilogue_func = nullptr;
        bool sync_per_iter = false; // 對齊 blockDim.x 並在每輪結尾插入執行緒區塊同步
    };

    struct codegen_paramters_struct {
        llvm::Value * gid;
        llvm::Value * stride;
        llvm::Type * indexType;
        llvm::Value * N_particle_val;
        llvm::Value * safe_main_end;
        llvm::Value * chunk_stride;
        bool needs_rest;
        myUint unroll_N;
    };

    codegen_paramters_struct parameters(vars * c0);
    void codegen(vars * c0, llvm::BasicBlock * L_ENTRY);
    void codegen(vars * c0);

} // namespace codegen::loop

#endif // LOOP_H
