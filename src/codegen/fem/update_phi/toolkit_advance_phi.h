#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_ADVANCE_PHI_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_ADVANCE_PHI_H

#include "../residual.h"

namespace codegen::fem::jacobi::update_phi::detail {

struct phi_advance_result {
    llvm::Value *total_res;
    llvm::Value *new_phi;
    llvm::Type *vecTy;
};

inline phi_advance_result advance_phi_step(
    llvm::IRBuilder<> &b,
    llvm::Value *g_phi_ptr,
    llvm::Value *g_rho_ptr,
    llvm::Value *g_res_ptr,
    llvm::Value *g_diag_ptr,
    llvm::Value *node_idx,
    llvm::Type *doubleType,
    unsigned int vector_width = 1
) {
    llvm::Type *vecTy = (vector_width > 1)
        ? static_cast<llvm::Type*>(llvm::FixedVectorType::get(doubleType, vector_width))
        : doubleType;

    auto *phi_ptr  = b.CreateGEP(doubleType, g_phi_ptr, node_idx);
    auto *phi_val  = b.CreateLoad(vecTy, phi_ptr, "phi_val");
    auto *rho_ptr  = b.CreateGEP(doubleType, g_rho_ptr, node_idx);
    auto *rho_val  = b.CreateLoad(vecTy, rho_ptr, "rho_val");
    auto *res_ptr  = b.CreateGEP(doubleType, g_res_ptr, node_idx);
    auto *res_val  = b.CreateLoad(vecTy, res_ptr, "res_val");
    auto *diag_ptr = b.CreateGEP(doubleType, g_diag_ptr, node_idx);
    auto *diag_val = b.CreateLoad(vecTy, diag_ptr, "diag_val");

    // True residual r_i = b_i - (K * phi)_i = rho_val + res_val
    auto *total_res  = b.CreateFAdd(rho_val, res_val, "true_res");
    auto *scaled_res = b.CreateFDiv(total_res, diag_val, "scaled_res");
    auto *new_phi    = b.CreateFAdd(phi_val, scaled_res, "new_phi");
    b.CreateStore(new_phi, phi_ptr);

    return phi_advance_result{
        .total_res = total_res,
        .new_phi   = new_phi,
        .vecTy     = vecTy
    };
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_ADVANCE_PHI_H
