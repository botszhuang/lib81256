#include "spatial_virtual_grid.h"
#include "llvm/llvm_ir.h"
#include <llvm/Support/TypeSize.h>

namespace spatial_virtual_grid::llvm_ir {

    template <typename T1>
    llvm::Value * compute_grid_index(llvm::IRBuilder<>& b,
             llvm::Value* x,
             const spatial_virtual_grid::vGridConfig<T1>& config,
             llvm::Type* doubleTy,
             llvm::Type* intTy)
    {
        auto vecTy = llvm::FixedVectorType::get(doubleTy, 2);
        auto vecIntTy = llvm::FixedVectorType::get(intTy, 2);
        auto e_count = llvm::ElementCount::get(2, false);

        // 1. 載入網格最小邊界 (min_x, min_y)
        auto min_x = llvm::ConstantFP::get(doubleTy, config.min_x);
        auto min_y = llvm::ConstantFP::get(doubleTy, config.min_y);
        llvm::Value * min_vec = llvm::UndefValue::get(vecTy);
        min_vec = b.CreateInsertElement(min_vec, min_x, b.getInt32(0), "min_x_elt");
        min_vec = b.CreateInsertElement(min_vec, min_y, b.getInt32(1), "min_y_elt");

        // 2. 載入網格間距倒數 (1/dx, 1/dy)
        auto inv_dx = llvm::ConstantFP::get(doubleTy, 1.0 / (double) config.dx);
        auto inv_dy = llvm::ConstantFP::get(doubleTy, 1.0 / (double) config.dy);
        llvm::Value * inv_dx_vec = llvm::UndefValue::get(vecTy);
        inv_dx_vec = b.CreateInsertElement(inv_dx_vec, inv_dx, b.getInt32(0), "inv_dx_elt");
        inv_dx_vec = b.CreateInsertElement(inv_dx_vec, inv_dy, b.getInt32(1), "inv_dy_elt");

        // 3. 計算正規化座標: (x - min) * inv_dx，並使用 maxnum 夾限至 >= 0.0 防止負數 FPToUI UB
        auto I00 = b.CreateFSub(x, min_vec, "sub_min");
        auto I0 = b.CreateFMul(I00, inv_dx_vec, "mul_inv_dx");

        auto zero_fp = llvm::ConstantFP::get(doubleTy, 0.0);
        auto zero_fp_vec = llvm::ConstantVector::getSplat(e_count, zero_fp);
        auto I0_clamped = b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, I0, zero_fp_vec, nullptr, "clamp_zero");

        auto I1 = b.CreateFPToUI(I0_clamped, vecIntTy, "fptoui_vec");

        // 4. 載入網格數量上限 (num_cells_x - 1, num_cells_y - 1)
        auto num_cells_x = llvm::ConstantInt::get(intTy, config.num_cells_x);
        auto num_cells_y = llvm::ConstantInt::get(intTy, config.num_cells_y);
        llvm::Value * num_cells_vec = llvm::UndefValue::get(vecIntTy);
        num_cells_vec = b.CreateInsertElement(num_cells_vec, num_cells_x, b.getInt32(0), "num_cells_x_elt");
        num_cells_vec = b.CreateInsertElement(num_cells_vec, num_cells_y, b.getInt32(1), "num_cells_y_elt");

        auto ONE_int = llvm::ConstantInt::get(intTy, 1);
        auto ONE_VEC_int = llvm::ConstantVector::getSplat(e_count, ONE_int);
        auto num_cells_vec_1 = b.CreateSub(num_cells_vec, ONE_VEC_int, "num_cells_sub_1");

        // 5. 使用 umin 進行上限 Clamp
        auto m = b.GetInsertBlock()->getModule();
        auto umin_func = llvm::Intrinsic::getOrInsertDeclaration(m, llvm::Intrinsic::umin, {vecIntTy});
        auto I = b.CreateCall(umin_func, {I1, num_cells_vec_1}, "clamp_idx");

        // 6. 2D 轉 1D 索引 (Row-Major: i * num_cells_y + j)
        auto i = b.CreateExtractElement(I, b.getInt32(0), "i");
        auto j = b.CreateExtractElement(I, b.getInt32(1), "j");
        return b.CreateNUWAdd(b.CreateNUWMul(i, num_cells_y, "mul_row"), j, "flat_grid_idx");
    }

    template llvm::Value* compute_grid_index<float>(llvm::IRBuilder<>&, llvm::Value*, const spatial_virtual_grid::vGridConfig<float>&, llvm::Type*, llvm::Type*);
    template llvm::Value* compute_grid_index<double>(llvm::IRBuilder<>&, llvm::Value*, const spatial_virtual_grid::vGridConfig<double>&, llvm::Type*, llvm::Type*);

} // namespace spatial_virtual_grid::llvm_ir
