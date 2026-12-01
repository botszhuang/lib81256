#ifndef CODEGEN_FEM_JACOBI_UPDATE_PHI_CHECK_H
#define CODEGEN_FEM_JACOBI_UPDATE_PHI_CHECK_H

#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/toolkit.h"
#include <array>
#include <cstdint>
#include <string>

namespace codegen::fem::jacobi::update_phi::check {

    enum class ArgOrder : unsigned {
        PHI = 0,
        RHO,
        RES,
        DIAG,
        B_SCALE_PTR,
        STOP_GLOBAL_PTR,
        TOTAL
    };

    struct vars {
        llvm::Module &m;
        mySize_t node_N;
        std::array<unsigned int, 3> threads_per_block;
        std::array<unsigned int, 3> blocks_per_grid;
        myUint vecter_width = 1;
        myUint unroll_N = 1;
        std::string func_name;
        llvm::Type * doubleType;
        int32_t Wrap_N = 32;
        int32_t Wrap_bytes = 4;
        double rtol = 1.0e-6;
        double atol = 1.0e-12;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("jacobi_update_phi_check", m, enable) {}
    };

    void codegen(vars * c0);

    struct arg {
        void * args[static_cast<unsigned int>(ArgOrder::TOTAL)]{};
        void set(
            CUdeviceptr &phi,
            CUdeviceptr &rho,
            CUdeviceptr &res,
            CUdeviceptr &diag,
            CUdeviceptr &b_scale_ptr,
            CUdeviceptr &stop_global_ptr,
            const func &f
        ) noexcept {
            if (!f.enable()) { return; }
            args[static_cast<unsigned int>(ArgOrder::PHI)]             = &phi;
            args[static_cast<unsigned int>(ArgOrder::RHO)]             = &rho;
            args[static_cast<unsigned int>(ArgOrder::RES)]             = &res;
            args[static_cast<unsigned int>(ArgOrder::DIAG)]            = &diag;
            args[static_cast<unsigned int>(ArgOrder::B_SCALE_PTR)]     = &b_scale_ptr;
            args[static_cast<unsigned int>(ArgOrder::STOP_GLOBAL_PTR)] = &stop_global_ptr;
        }
    };

} // namespace codegen::fem::jacobi::update_phi::check

#endif // CODEGEN_FEM_JACOBI_UPDATE_PHI_CHECK_H
