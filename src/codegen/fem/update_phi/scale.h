#ifndef CODEGEN_FEM_JACOBI_UPDATE_PHI_SCALE_H
#define CODEGEN_FEM_JACOBI_UPDATE_PHI_SCALE_H

#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/toolkit.h"
#include <array>
#include <string>

namespace codegen::fem::jacobi::update_phi::scale {

    enum class ArgOrder : unsigned {
        RHO = 0,
        B_SCALE_PTR,
        TOTAL
    };

    struct vars {
        llvm::Module &m;
        mySize_t node_N;
        std::array<unsigned int, 3> threads_per_block;
        std::array<unsigned int, 3> blocks_per_grid;
        std::string func_name;
        llvm::Type * doubleType;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("jacobi_rhs_scale", m, enable) {}
    };

    void codegen(vars * c0);

    struct arg {
        void * args[static_cast<unsigned int>(ArgOrder::TOTAL)]{};
        void set(
            CUdeviceptr &rho,
            CUdeviceptr &b_scale_ptr,
            const func &f
        ) noexcept {
            if (!f.enable()) { return; }
            args[static_cast<unsigned int>(ArgOrder::RHO)]         = &rho;
            args[static_cast<unsigned int>(ArgOrder::B_SCALE_PTR)] = &b_scale_ptr;
        }
    };

} // namespace codegen::fem::jacobi::update_phi::scale

#endif // CODEGEN_FEM_JACOBI_UPDATE_PHI_SCALE_H
