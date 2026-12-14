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
    unsigned int vector_width = 1,
    double omega = 1.0
) {
    llvm::Type *vecTy = (vector_width > 1)
        ? static_cast<llvm::Type*>(llvm::FixedVectorType::get(doubleType, vector_width))
        : doubleType;

    auto *phi_ptr  = b.CreateGEP(doubleType, g_phi_ptr,  node_idx, "phi_ptr");
    auto *phi_val  = b.CreateLoad(vecTy, phi_ptr, "phi_val");
    auto *rho_ptr  = b.CreateGEP(doubleType, g_rho_ptr,  node_idx, "rho_ptr");
    auto *rho_val  = b.CreateLoad(vecTy, rho_ptr, "rho_val");
    auto *res_ptr  = b.CreateGEP(doubleType, g_res_ptr,  node_idx, "res_ptr");
    auto *res_val  = b.CreateLoad(vecTy, res_ptr, "res_val");
    auto *diag_ptr = b.CreateGEP(doubleType, g_diag_ptr, node_idx, "diag_ptr");
    auto *diag_val = b.CreateLoad(vecTy, diag_ptr, "diag_val");

    // True residual r_i = b_i - (K * phi)_i = rho_val + res_val (維持未縮放以供收斂判定)
    auto *total_res  = b.CreateFAdd(rho_val, res_val, "true_res");
    auto *scaled_res = b.CreateFDiv(total_res, diag_val, "scaled_res");

    auto *omega_scal = llvm::ConstantFP::get(doubleType, omega);
    llvm::Value *omega_val = (vector_width > 1)
        ? b.CreateVectorSplat(vector_width, omega_scal)
        : omega_scal;
    auto *damped_res = b.CreateFMul(omega_val, scaled_res, "damped_res");
    auto *new_phi    = b.CreateFAdd(phi_val, damped_res, "new_phi");
    b.CreateStore(new_phi, phi_ptr);

    return phi_advance_result{
        .total_res = total_res,
        .new_phi   = new_phi,
        .vecTy     = vecTy
    };
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_ADVANCE_PHI_H
