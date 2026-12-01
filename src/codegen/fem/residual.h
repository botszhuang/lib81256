#ifndef CODEGEN_FEM_JACOBI_RESIDUAL_H
#define CODEGEN_FEM_JACOBI_RESIDUAL_H

#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/toolkit.h"
#include <array>
#include <string>

namespace codegen::fem::jacobi::residual {

    enum class GLOBAL_PRT : unsigned {
        CELLS = 0,
        PHI,
        G_PRT,
        RES,
        TOTAL
    };

    struct vars {
        llvm::Module &m;
        myUint veritice_dim;
        myUint veritice_N_per_cell;
        mySize_t cell_N;
        mySize_t free_node_N;
        std::array<unsigned int, 3> threads_per_block;
        std::array<unsigned int, 3> blocks_per_grid;
        myUint unroll_N;
        std::string func_name;
        llvm::Type * doubleType;
        llvm::Type * verticesIdType;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("jacobi_residual", m, enable) {}
    };

    loop::vars params(llvm::IRBuilder<> &b, vars * c0);
    void codegen(vars * c0);

    struct arg {
        void * args[static_cast<unsigned int>(GLOBAL_PRT::TOTAL)]{};
        void set(
            CUdeviceptr &cells,
            CUdeviceptr &phi,
            CUdeviceptr &g_prt,
            CUdeviceptr &res,
            const func &f
        ) noexcept {
            if (!f.enable()) { return; }

            args[static_cast<unsigned int>(GLOBAL_PRT::CELLS)] = &cells;
            args[static_cast<unsigned int>(GLOBAL_PRT::PHI)]   = &phi;
            args[static_cast<unsigned int>(GLOBAL_PRT::G_PRT)] = &g_prt;
            args[static_cast<unsigned int>(GLOBAL_PRT::RES)]   = &res;
        }
    };

} // namespace codegen::fem::jacobi::residual

#endif // CODEGEN_FEM_JACOBI_RESIDUAL_H
