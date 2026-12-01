#ifndef FEM_E_H
#define FEM_E_H

#include "toolkit/func_and_name.h"
#include "mapToLLVMtype.h"

namespace codegen::fem::E {

    enum class ArgOrder : unsigned {
        CELLS = 0,
        NODE_PHI,
        V01V02,
        CELL_E,
        TOTAL
    };

    struct vars {
        llvm::Module &m;
        std::string func_name;
        myUint veritice_N_per_cell;
        myUint veritice_dim;
        mySize_t cell_N;
        myUint unroll_N;
        std::array<unsigned int, 3> threads_per_block;
        std::array<unsigned int, 3> blocks_per_grid;
        llvm::Type * doubleType;
        llvm::Type * verticesIdType;
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("E", m, enable) {}
    };

    void codegen(vars * args);

    struct arg {
        void* args[static_cast<unsigned>(ArgOrder::TOTAL)]{};

        void set(
            auto & d_cells,    // node index per cell
            auto & d_node_phi, // phi on nodes
            auto & d_v01v02,   // vertex vectors v01 and v02
            auto & d_cell_E,   // device pointer to cell E data
            const func& f
        ) noexcept {
            if (!f.enable()) { return; }
            args[static_cast<unsigned>(ArgOrder::CELLS)]    = &d_cells;
            args[static_cast<unsigned>(ArgOrder::NODE_PHI)] = &d_node_phi;
            args[static_cast<unsigned>(ArgOrder::V01V02)]   = &d_v01v02;
            args[static_cast<unsigned>(ArgOrder::CELL_E)]   = &d_cell_E;
        }
    };

} // namespace codegen::fem::E

#endif // FEM_E_H
