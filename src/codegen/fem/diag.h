#ifndef CODEGEN_FEM_DIAG_H
#define CODEGEN_FEM_DIAG_H

#include "loop.h"
#include "mapToLLVMtype.h"
#include "toolkit/toolkit.h"

namespace codegen::fem::diag {

    enum class ArgOrder {
        CELLS,
        GSS,
        DIAG,
        TOTAL
    };

    struct vars {
        llvm::Module &m ;
        std::string func_name ;
        myUint  veritice_N_per_cell ;
        mySize_t cell_N ;
        myUint unroll_N ;
        std::array<unsigned int, 3> threads_per_block ;
        std::array<unsigned int, 3> blocks_per_grid ;
        llvm::Type * doubleType ;
        llvm::Type * verticesIdType = nullptr ;
        llvm::Type * cell_elem_ty = nullptr ;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("diag", m, enable) {}
    };

    void codegen( vars * args );

    struct arg {
        void* args[static_cast<unsigned>(ArgOrder::TOTAL)]{};
        
        void set ( 
            auto & d_cells, // device pointer to cell data
            auto & d_gss,   // device pointer to stiffness matrix
            auto & d_diag,  // device pointer to diagonal
            const func& f  
        ) noexcept {
            if(!f.enable()) { return; }
            args[static_cast<unsigned>(ArgOrder::CELLS)] = &d_cells;
            args[static_cast<unsigned>(ArgOrder::GSS)]   = &d_gss;
            args[static_cast<unsigned>(ArgOrder::DIAG)]  = &d_diag;
        }
    };

}
#endif // CODEGEN_FEM_LOCAL_STIFFNESS_MATRIX_DIAG_H
