#ifndef CODEGEN_ACCELERATE_CONST_Q_MASS_H
#define CODEGEN_ACCELERATE_CONST_Q_MASS_H

#include <type_traits>
#include "llvm_ir.h"
#include "api/api.h"
#include "toolkit/toolkit.h"
#include "hash_table/spatial_virtual_grid.h"

namespace codegen::accelerate::const_q_mass {

    enum ArgOrder {
        A_OUT = 0,
        P_X1,
        CELL_E_IN,
        Q_M,
        CSR_INDEX,
        CSR_TABLE,
        CELLS,
        NODES,
        TOTAL
    };

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("A_const_q_mass", m, enable) {}
    };

    struct arg {
        void * args[static_cast<std::size_t>(ArgOrder::TOTAL)]{};

        void set(
            CUdeviceptr& A,
            CUdeviceptr& X_current,
            CUdeviceptr& cell_E,
            CUdeviceptr& q_over_mass,
            CUdeviceptr& d_csr_index,
            CUdeviceptr& d_csr_table,
            CUdeviceptr& d_cells,
            CUdeviceptr& d_nodes,
            const func& f
        ) noexcept {
            if (!f.enable()) return;
            args[static_cast<std::size_t>(ArgOrder::A_OUT)]     = &A;
            args[static_cast<std::size_t>(ArgOrder::P_X1)]      = &X_current;
            args[static_cast<std::size_t>(ArgOrder::CELL_E_IN)] = &cell_E;
            args[static_cast<std::size_t>(ArgOrder::Q_M)]       = &q_over_mass;
            args[static_cast<std::size_t>(ArgOrder::CSR_INDEX)] = &d_csr_index;
            args[static_cast<std::size_t>(ArgOrder::CSR_TABLE)] = &d_csr_table;
            args[static_cast<std::size_t>(ArgOrder::CELLS)]     = &d_cells;
            args[static_cast<std::size_t>(ArgOrder::NODES)]     = &d_nodes;
        }
    };

    inline void set_multi_buffers(
        arg * args,
        auto& A,
        auto& X,
        auto& cell_E,
        CUdeviceptr& q_over_mass,
        CUdeviceptr& d_csr_index,
        CUdeviceptr& d_csr_table,
        CUdeviceptr& d_cells,
        CUdeviceptr& d_nodes,
        const unsigned int bufferSize,
        const func& f
    ) noexcept {
        if (!f.enable()) return;
        for (unsigned int i = 0; i < bufferSize; ++i) {
            args[i].set(
                A[i], X[i], cell_E[i], q_over_mass,
                d_csr_index, d_csr_table, d_cells, d_nodes, f
            );
        }
    }

    template <typename T1>
    struct var {
        llvm::Module &m;
        T1 dt;
        myUint dim;
        mySize_t particle_N;
        std::array<myUint, 3> threads_per_block;
        std::array<myUint, 3> blocks_per_grid;
        llvm::Type * intTy;
        spatial_virtual_grid::vGridConfig<T1> config;
        myUint unroll_N;
        std::string func_name;
        T1 in_cell_eps = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
        llvm::Type * flagTy = nullptr;
    };

    template <typename T1>
    void codegen(var<T1> &va);

    struct acc {
        func fn;
        std::vector<arg> args;
        std::array<unsigned int, 3> blocks;
        std::array<unsigned int, 3> threads;

        acc() = default;
        acc(
            func fn_in,
            std::vector<arg> args_in,
            const std::array<unsigned int, 3>& blocks_in,
            const std::array<unsigned int, 3>& threads_in
        )
            : fn(std::move(fn_in))
            , args(std::move(args_in))
            , blocks(blocks_in)
            , threads(threads_in) {}

        acc(
            CUmodule m,
            auto& A,
            auto& X,
            auto& cell_E,
            CUdeviceptr& q_m,
            CUdeviceptr& d_csr_index,
            CUdeviceptr& d_csr_table,
            CUdeviceptr& d_cells,
            CUdeviceptr& d_nodes,
            const std::array<unsigned int, 3>& blocks_in,
            const std::array<unsigned int, 3>& threads_in,
            unsigned int steps
        )
            : fn(m, true)
            , args(steps)
            , blocks(blocks_in)
            , threads(threads_in)
        {
            set_multi_buffers(
                args.data(), A, X, cell_E, q_m,
                d_csr_index, d_csr_table, d_cells, d_nodes,
                steps, fn
            );
        }
    };

} // namespace codegen::accelerate::const_q_mass

#endif // CODEGEN_ACCELERATE_CONST_Q_MASS_H
