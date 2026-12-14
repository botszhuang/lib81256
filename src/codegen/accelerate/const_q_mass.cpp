#include "const_q_mass.h"
#include "codegen/toolkit/toolkit.h"
#include "hash_table/spatial_virtual_grid.h"
#include "loop/loop.h"

namespace codegen::accelerate::const_q_mass {

template <typename T1>
struct var_struct {
    llvm::Value * out_A_ptr;
    llvm::Value * p1_ptr;
    llvm::Value * cell_E_ptr;
    llvm::Value * q_m_ptr;
    llvm::Value * index_ptr;
    llvm::Value * table_ptr;
    llvm::Value * cells_ptr;
    llvm::Value * nodes_ptr;
    llvm::Type  * doubleTy;
    llvm::Type  * doubleVecTy;
    llvm::Type  * intTy;
    unsigned int  dim;
    spatial_virtual_grid::vGridConfig<T1> config;
    T1            in_cell_eps;

    // shared memory locker (同一粒子僅由第一個命中的三角形寫入加速度)
    llvm::Value     * flag_sharedArray;
    llvm::ArrayType * sharedArrayTy;
};

template <typename T1>
inline void A_func(llvm::IRBuilder<> &b, var_struct<T1> *g, llvm::Value *idx) {
    auto &ctx = b.getContext();
    auto *current_func = b.GetInsertBlock()->getParent();
    auto *m = current_func->getParent();
    GPUArchitecture gpu(m->getTargetTriple().str());

    auto *is_in_range_bb = llvm::BasicBlock::Create(ctx, "acc_in_range", current_func);
    auto *is_first_bb    = llvm::BasicBlock::Create(ctx, "acc_is_first", current_func);
    auto *compute_acc_bb = llvm::BasicBlock::Create(ctx, "acc_compute",  current_func);
    auto *merge_bb       = llvm::BasicBlock::Create(ctx, "acc_merge",    current_func);

    // 1. 讀取粒子座標並定位空間虛擬網格桶 (Bucket)
    auto *p1 = codegen::particle::get(b, g->doubleVecTy, g->p1_ptr, idx, "p1");
    auto *p1_grid_index = spatial_virtual_grid::llvm_ir::compute_grid_index(
        b, p1, g->config, g->doubleTy, g->intTy
    );

    auto *raw_tid_z = get_threadId_z(b, gpu);
    auto *z_ext = ( raw_tid_z->getType() == g->intTy ) ? raw_tid_z : b.CreateZExtOrTrunc(raw_tid_z, g->intTy, "z_ext");

    const auto &DL    = m->getDataLayout();
    auto *intVec2     = llvm::FixedVectorType::get(g->intTy, 2);
    auto *index_gep   = b.CreateInBoundsGEP(g->intTy, g->index_ptr, p1_grid_index, "csr_idx_ptr");
    auto *index_vec   = b.CreateAlignedLoad(intVec2, index_gep, DL.getABITypeAlign(g->intTy), "csr_idx_vec");
    auto *idx_current = b.CreateExtractElement(index_vec, b.getInt32(0), "idx_current");
    auto *idx_next    = b.CreateExtractElement(index_vec, b.getInt32(1), "idx_next");

    auto *h_list_idx = b.CreateAdd(idx_current, z_ext, "h_list_idx");
    auto *in_range   = b.CreateICmpULT(h_list_idx, idx_next, "in_range");
    b.CreateCondBr(in_range, is_in_range_bb, merge_bb);

    // 2. 檢查粒子是否位於該候選三角形內
    b.SetInsertPoint(is_in_range_bb);
    auto *cell_id_ptr = b.CreateGEP(g->intTy, g->table_ptr, h_list_idx, "cell_id_ptr");
    auto *cell_id     = b.CreateLoad(g->intTy, cell_id_ptr, "cell_id");

    auto *vertex_indices = codegen::triangle::indices(b, g->cells_ptr, cell_id, g->intTy);
    auto  A_verts        = codegen::triangle::position(b, vertex_indices, g->nodes_ptr, g->doubleTy);

    auto *a0   = codegen::triangle::twoTimesArea(b, p1, A_verts[1], A_verts[2]);
    auto *a1   = codegen::triangle::twoTimesArea(b, p1, A_verts[2], A_verts[0]);
    auto *a2   = codegen::triangle::twoTimesArea(b, p1, A_verts[0], A_verts[1]);
    auto *ABC  = codegen::triangle::twoTimesArea(b, A_verts[0], A_verts[1], A_verts[2]);
    auto *a012 = sum_3_vars(b, a0, a1, a2);

    auto *dA_a       = b.CreateFSub(ABC, a012);
    auto *dA_norm    = b.CreateFDiv(dA_a, ABC, "dA_norm");
    auto *fabs_dA    = b.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, dA_norm);
    auto *epsilon    = llvm::ConstantFP::get(g->doubleTy, static_cast<double>(g->in_cell_eps));
    auto *is_in_cell = b.CreateFCmpOLT(fabs_dA, epsilon, "is_in_cell");
    b.CreateCondBr(is_in_cell, is_first_bb, merge_bb);

    // 3. 確保共用邊上的粒子只由一個 Z 執行緒寫入
    b.SetInsertPoint(is_first_bb);
    auto *shared_flag_ptr = locker::thread_private_slot_ptr(
        b, g->flag_sharedArray, g->sharedArrayTy, g->intTy
    );
    auto *is_first = locker::try_claim_element(
        b, shared_flag_ptr, idx, g->sharedArrayTy->getElementType()
    );
    b.CreateCondBr(is_first, compute_acc_bb, merge_bb);

    // 4. Field-to-Particle 插值：A[idx] = (q / m)[idx] * cell_E[cell_id]
    b.SetInsertPoint(compute_acc_bb);
    auto *E_ptr = b.CreateGEP(g->doubleVecTy, g->cell_E_ptr, cell_id, "cell_E_ptr");
    auto *E_val = b.CreateLoad(g->doubleVecTy, E_ptr, "e_vec");

    auto *q_mass_ptr = b.CreateGEP(g->doubleTy, g->q_m_ptr, idx, "q_mass_ptr");
    auto *q_mass_val = b.CreateLoad(g->doubleTy, q_mass_ptr, "q_mass_val");
    auto *q_mass_vec = b.CreateVectorSplat(g->dim, q_mass_val, "q_mass_vec");

    auto *update_A  = b.CreateFMul(q_mass_vec, E_val, "A_val");
    auto *out_A_ptr = b.CreateGEP(g->doubleVecTy, g->out_A_ptr, idx, "out_A");
    b.CreateStore(update_A, out_A_ptr);
    b.CreateBr(merge_bb);

    b.SetInsertPoint(merge_bb);
}

template <typename T1>
void codegen(var<T1> &va) {
    llvm::LLVMContext &ctx = va.m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*> funcInputTys(static_cast<std::size_t>(ArgOrder::TOTAL), global_memory_ptr(b));
    auto *funcTy = llvm::FunctionType::get(voidType(b), funcInputTys, false);
    auto *func   = llvm::Function::Create(funcTy, LLVMextlink, va.func_name, &va.m);
    func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    auto *doubleTy    = mapToLLVMtype(va.dt, ctx);
    auto *doubleVecTy = llvm::FixedVectorType::get(doubleTy, va.dim);

    auto block_x_threads = va.threads_per_block[0];
    auto [flag_sharedArray, sharedArrayTy] = locker::init_shared_flag(
        va.m, b, block_x_threads, va.flagTy
    );

    var_struct<T1> g {
        .out_A_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::A_OUT)),
        .p1_ptr           = func->getArg(static_cast<unsigned>(ArgOrder::P_X1)),
        .cell_E_ptr       = func->getArg(static_cast<unsigned>(ArgOrder::CELL_E_IN)),
        .q_m_ptr          = func->getArg(static_cast<unsigned>(ArgOrder::Q_M)),
        .index_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::CSR_INDEX)),
        .table_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::CSR_TABLE)),
        .cells_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::CELLS)),
        .nodes_ptr        = func->getArg(static_cast<unsigned>(ArgOrder::NODES)),
        .doubleTy         = doubleTy,
        .doubleVecTy      = doubleVecTy,
        .intTy            = va.intTy,
        .dim              = va.dim,
        .config           = va.config,
        .in_cell_eps      = va.in_cell_eps,
        .flag_sharedArray = flag_sharedArray,
        .sharedArrayTy    = sharedArrayTy
    };

    auto l_threads = va.threads_per_block;
    l_threads[2] = 1;

    loop::vars l00 {
        .b                 = b,
        .N_particle        = va.particle_N,
        .threads_per_block = l_threads,
        .blocks_per_grid   = va.blocks_per_grid,
        .unroll_N          = va.unroll_N,
        .kernel_body_func  = [g](llvm::IRBuilder<> &builder, llvm::Value *idx) mutable {
            A_func(builder, &g, idx);
        },
        .prologue_func     = [g](llvm::IRBuilder<> &builder) {
            auto slot_ptr = locker::thread_private_slot_ptr(builder, g.flag_sharedArray, g.sharedArrayTy, g.intTy);
            locker::zero_shared_flag(builder, slot_ptr, g.sharedArrayTy->getElementType());
        },
        .sync_per_iter     = true
    };

    auto *entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
    loop::codegen(&l00, entry_bb);
    b.CreateRetVoid();
}

template void codegen<double>(var<double>&);
template void codegen<float>(var<float>&);

} // namespace codegen::accelerate::const_q_mass
