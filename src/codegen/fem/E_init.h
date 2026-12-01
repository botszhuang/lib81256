#ifndef FEM_E_INIT_H
#define FEM_E_INIT_H

#include "toolkit/func_and_name.h"
#include "mapToLLVMtype.h"

namespace codegen::fem::E::init {

    enum class ArgOrder {
        CELLS = 0,
        V_POS,
        V01V02,
        TOTAL
    };
    
    struct vars{
        llvm::Module &m ;
        std::string func_name ;
        myUint veritice_N_per_cell ;
        myUint veritice_dim ;
        mySize_t vertices_N ;
        mySize_t cell_N ;
        myUint unroll_N ;
        std::array<unsigned int, 3> threads_per_block ;
        std::array<unsigned int, 3> blocks_per_grid ;
        llvm::Type * doubleType ;
        llvm::Type * verticesIdType ;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("E_init", m, enable) {}
    };

    void codegen( vars * c0 );

    struct arg {
        void* args[static_cast<unsigned>(ArgOrder::TOTAL)]{};
        
        void set ( 
            auto & d_cells, // device pointer to cell data
            auto & d_v_pos, // device pointer to vertex position data
            auto & d_v01v02, // device pointer to E_init data
            const func& f  
        ) noexcept {
            if(!f.enable()) { return; }
            args[static_cast<unsigned>(ArgOrder::CELLS)] = &d_cells;
            args[static_cast<unsigned>(ArgOrder::V_POS)] = &d_v_pos;
            args[static_cast<unsigned>(ArgOrder::V01V02)] = &d_v01v02;
        }
    };

}

#endif 
