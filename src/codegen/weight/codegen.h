#ifndef CODEGEN_WEIGHT_CODEGEN_H
#define CODEGEN_WEIGHT_CODEGEN_H

#include "codegen/weight/struct.h"
#include "codegen/toolkit/toolkit.h"
#include <type_traits>
#include "mapToLLVMtype.h"
#include "spatial_virtual_grid.h"

namespace codegen::weight {

    enum class argOrder: std::size_t {
        P_X1 = 0,
        P_Charge = 1,
        CSR_INDEX = 2,
        CSR_TABLE,
        CELLS,
        NODES,
        RHO,
        TOTAL
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr)
            : codegen::DynamicFunc("weight", m) {}
    };

    namespace periodic {
        struct func : public codegen::DynamicFunc {
            explicit func(unsigned int NUM_NODES, CUmodule m = nullptr, bool enable = false)
                : codegen::DynamicFunc("weight_periodic" + std::to_string(NUM_NODES), m, enable) {}

            explicit func(std::string custom_name, CUmodule m = nullptr, bool enable = false)
                : codegen::DynamicFunc(std::move(custom_name), m, enable) {}
        };

        enum class argOrder : std::size_t {
            RHO = 0,
            PERIODIC_NODE_PAIRS = 1,
            TOTAL
        };
    } // namespace periodic

    template <typename T1>
    struct vars {
        llvm::Module& m;
        mySize_t particle_N;
        std::array<myUint, 3> threads_per_block;
        std::array<myUint, 3> blocks_per_grid;
        myUint node_N_per_cell;
        myUint node_dim;
        llvm::Type* doubleTy;
        llvm::Type* intTy;
        spatial_virtual_grid::vGridConfig<T1> config;
        std::string func_name;
        myUint unroll_N = 1;
        T1 in_cell_eps = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    };

    template <typename T1>
    void codegen(vars<T1>* c0);

} // namespace codegen::weight

namespace codegen::weight::periodic {

    template <typename T1>
    struct vars {
        llvm::Module& m;
        mySize_t particle_N;
        myUint group_size;
        std::array<myUint, 3> threads_per_block;
        std::array<myUint, 3> blocks_per_grid;
        llvm::Type* doubleTy;
        llvm::Type* intTy;
        std::string func_name;
        myUint unroll_N = 1;
        bool enable = false;
    };

    template <typename T1>
    void codegen(vars<T1>* c0);

} // namespace codegen::weight::periodic

namespace codegen::weight {
    struct arg {
        void* args[static_cast<std::size_t>(argOrder::TOTAL)]{};

        void set(
            CUdeviceptr& X_current,
            CUdeviceptr& d_Charge,
            CUdeviceptr& d_csr_index,
            CUdeviceptr& d_csr_table,
            CUdeviceptr& d_cells,
            CUdeviceptr& d_nodes,
            CUdeviceptr& d_rho
        ) noexcept {
            args[static_cast<std::size_t>(argOrder::P_X1)]      = &X_current;
            args[static_cast<std::size_t>(argOrder::P_Charge)]  = &d_Charge;
            args[static_cast<std::size_t>(argOrder::CSR_INDEX)] = &d_csr_index;
            args[static_cast<std::size_t>(argOrder::CSR_TABLE)] = &d_csr_table;
            args[static_cast<std::size_t>(argOrder::CELLS)]     = &d_cells;
            args[static_cast<std::size_t>(argOrder::NODES)]     = &d_nodes;
            args[static_cast<std::size_t>(argOrder::RHO)]       = &d_rho;
        }
    };

} // namespace codegen::weight

namespace codegen::weight::periodic {
    struct arg {
        void* args[static_cast<std::size_t>(periodic::argOrder::TOTAL)]{};

        void set(
            CUdeviceptr& d_rho,
            CUdeviceptr& d_NODE_ARRAY,
            const func& wp_f
        ) noexcept {
            if (!wp_f.enable()) return;
            args[static_cast<std::size_t>(periodic::argOrder::RHO)]                 = &d_rho;
            args[static_cast<std::size_t>(periodic::argOrder::PERIODIC_NODE_PAIRS)] = &d_NODE_ARRAY;
        }
    };

} // namespace codegen::weight::periodic

#endif // CODEGEN_WEIGHT_CODEGEN_H
