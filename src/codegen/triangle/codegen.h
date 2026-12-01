#ifndef CODEGEN_TRIANGLE_AREA_CODEGEN_H
#define CODEGEN_TRIANGLE_AREA_CODEGEN_H

#include "codegen/toolkit/toolkit.h"

namespace codegen::cell_area::triangle {

    enum class argOrder {
        CELL_ID = 0 ,
        CELL_AREA = 1 , 
        NODE_POSITION,
        TOTAL   
    };

    struct vars {
        llvm::Module &m ;
        mySize_t cells_N ;
        std::array<myUint, 3> threads_per_block ;
        std::array<myUint, 3> blocks_per_grid ;
        std::string func_name ;
        llvm::Type * doubleTy ;
        myUint unroll_N = 1 ;
    };

    struct arg {
        void *args[(int)(argOrder::TOTAL)]{};

        arg() = default ;
        arg(void *d_cell_id, void *d_cell_area, void *d_node_position) {
            args[(int)(argOrder::CELL_ID)]       = d_cell_id;
            args[(int)(argOrder::CELL_AREA)]     = d_cell_area;
            args[(int)(argOrder::NODE_POSITION)] = d_node_position;
        }
    };

    void codegen(vars * args) ;

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr) : codegen::DynamicFunc("triangle_area", m) {}
    };

}
#endif // CODEGEN_TRIANGLE_AREA_CODEGEN_H

