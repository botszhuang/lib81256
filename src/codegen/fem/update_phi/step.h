#ifndef CODEGEN_FEM_JACOBI_UPDATE_PHI_STEP_H
#define CODEGEN_FEM_JACOBI_UPDATE_PHI_STEP_H

#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/toolkit.h"
#include <array>
#include <string>

namespace codegen::fem::jacobi::update_phi::step {

    enum class ArgOrder : unsigned {
        PHI = 0,
        RHO,
        RES,
        DIAG,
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
        double omega = 1.0;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("jacobi_update_phi_step", m, enable) {}
    };

    void codegen(vars * c0);

    struct arg {
        void * args[static_cast<unsigned int>(ArgOrder::TOTAL)]{};
        void set(
            CUdeviceptr &phi,
            CUdeviceptr &rho,
            CUdeviceptr &res,
            CUdeviceptr &diag,
            const func &f
        ) noexcept {
            if (!f.enable()) { return; }
            args[static_cast<unsigned int>(ArgOrder::PHI)]  = &phi;
            args[static_cast<unsigned int>(ArgOrder::RHO)]  = &rho;
            args[static_cast<unsigned int>(ArgOrder::RES)]  = &res;
            args[static_cast<unsigned int>(ArgOrder::DIAG)] = &diag;
        }
    };

} // namespace codegen::fem::jacobi::update_phi::step

namespace codegen::fem::jacobi::update_phi {
}

#endif // CODEGEN_FEM_JACOBI_UPDATE_PHI_STEP_H
