#ifndef CODEGEN_BOUNDARY_INIT_H
#define CODEGEN_BOUNDARY_INIT_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "codegen/toolkit/toolkit.h"
#include "mapToLLVMtype.h"
#include "hash_table/spatial_virtual_grid.h"

namespace codegen::boundary {

    // generics.h
    template <typename T1>
    inline constexpr double eps_u_val   = (std::is_same_v<T1, float> ?  1.0e-5 :  1.0e-9);
    template <typename T1>
    inline constexpr double t_min_sec   = (std::is_same_v<T1, float> ? -1.0e-5 : -1.0e-7);

    // 二次角落檢查容許極微小負值，吸收旋轉角落交點的浮點捨入誤差（第一面牆因法向內推 t 約為 -1e-3，絕不誤觸）
    // periodic.cpp & rebounce.cpp
    template <typename T1>
    inline constexpr double eps_rem_val = (std::is_same_v<T1, float> ?  1.0e-4 :  1.0e-6);
    inline constexpr double pos_nudge   = 1.0e-3;

    enum class LABEL : uint8_t {
        none            = 0,
        periodic_init   = 1,
        rebounce_init   = 2,
        periodic_second = 3,
        rebounce_second = 4
    };

    template <typename T1>
    struct vars {
        llvm::Module& m;
        mySize_t particle_N;
        std::array<myUint, 3> threads_per_block;
        std::array<myUint, 3> blocks_per_grid;
        myUint dim;
        llvm::Type* doubleTy;
        llvm::Type* intTy;
        spatial_virtual_grid::vGridConfig<T1> config;
        mySize_t edge_hash_table_max;
        LABEL label = LABEL::periodic_init;
        std::string func_name = "";
        myUint unroll_N = 1;
        bool enable = true;
        llvm::Type* flagTy = nullptr;
    };

} // namespace codegen::boundary

namespace codegen::boundary::periodic {

    // Periodic 專用輸入順序：包含 SHIFT_TABLE，不含 P_V0
    enum class argOrder : std::size_t {
        P_X0 = 0,
        P_X1 = 1,
        WALL_INDEX = 2,
        WALL_TABLE = 3,
        SHIFT_TABLE = 4,
        EDGE_LIST = 5,
        NODE_LIST = 6,
        P_IS_CROSS = 7,
        TOTAL
    };

    struct func : public codegen::DynamicFunc {
        explicit func(
            CUmodule m = nullptr,
            bool enable = true,
            std::string func_name = ""
        )
            : codegen::DynamicFunc(
                  func_name.empty() ? "boundary_periodic_0" : std::move(func_name),
                  m,
                  enable
              ) {}
    };

    template <typename T1>
    void codegen(codegen::boundary::vars<T1>* c0);

    // BP0 與 BP1 共用同一組 BP_args
    struct arg {
        void* args[static_cast<std::size_t>(argOrder::TOTAL)]{};

        void set(
            CUdeviceptr& X0,
            CUdeviceptr& X1,
            CUdeviceptr& d_wall_index,
            CUdeviceptr& d_wall_table,
            CUdeviceptr& d_shift_table,
            CUdeviceptr& d_edge_list,
            CUdeviceptr& d_node_list,
            CUdeviceptr& d_is_cross,
            bool enable = true
        ) noexcept {
            if (!enable) return;
            args[static_cast<std::size_t>(argOrder::P_X0)]        = &X0;
            args[static_cast<std::size_t>(argOrder::P_X1)]        = &X1;
            args[static_cast<std::size_t>(argOrder::WALL_INDEX)]  = &d_wall_index;
            args[static_cast<std::size_t>(argOrder::WALL_TABLE)]  = &d_wall_table;
            args[static_cast<std::size_t>(argOrder::SHIFT_TABLE)] = &d_shift_table;
            args[static_cast<std::size_t>(argOrder::EDGE_LIST)]   = &d_edge_list;
            args[static_cast<std::size_t>(argOrder::NODE_LIST)]   = &d_node_list;
            args[static_cast<std::size_t>(argOrder::P_IS_CROSS)]  = &d_is_cross;
        }

        void set(
            CUdeviceptr& X0,
            CUdeviceptr& X1,
            CUdeviceptr& d_wall_index,
            CUdeviceptr& d_wall_table,
            CUdeviceptr& d_shift_table,
            CUdeviceptr& d_edge_list,
            CUdeviceptr& d_node_list,
            CUdeviceptr& d_is_cross,
            const codegen::DynamicFunc& bp_f
        ) noexcept {
            set(X0, X1, d_wall_index, d_wall_table, d_shift_table, d_edge_list, d_node_list, d_is_cross, bp_f.enable());
        }
    };

} // namespace codegen::boundary::periodic

namespace codegen::boundary::rebounce {

    // Rebounce 專用輸入順序：包含 P_V0，不含 SHIFT_TABLE
    enum class argOrder : std::size_t {
        P_X0 = 0,
        P_X1 = 1,
        P_V0 = 2,
        WALL_INDEX = 3,
        WALL_TABLE = 4,
        EDGE_LIST = 5,
        NODE_LIST = 6,
        P_IS_CROSS = 7,
        TOTAL
    };

    struct func : public codegen::DynamicFunc {
        explicit func(
            CUmodule m = nullptr,
            bool enable = true,
            std::string func_name = ""
        )
            : codegen::DynamicFunc(
                  func_name.empty() ? "boundary_rebounce_0" : std::move(func_name),
                  m,
                  enable
              ) {}
    };

    template <typename T1>
    void codegen(codegen::boundary::vars<T1>* c0);

    // BW0 與 BW1 共用同一組 BW_args
    struct arg {
        void* args[static_cast<std::size_t>(argOrder::TOTAL)]{};

        void set(
            CUdeviceptr& X0,
            CUdeviceptr& X1,
            CUdeviceptr& V0,
            CUdeviceptr& d_wall_index,
            CUdeviceptr& d_wall_table,
            CUdeviceptr& d_edge_list,
            CUdeviceptr& d_node_list,
            CUdeviceptr& d_is_cross,
            bool enable = true
        ) noexcept {
            if (!enable) return;
            args[static_cast<std::size_t>(argOrder::P_X0)]       = &X0;
            args[static_cast<std::size_t>(argOrder::P_X1)]       = &X1;
            args[static_cast<std::size_t>(argOrder::P_V0)]       = &V0;
            args[static_cast<std::size_t>(argOrder::WALL_INDEX)] = &d_wall_index;
            args[static_cast<std::size_t>(argOrder::WALL_TABLE)] = &d_wall_table;
            args[static_cast<std::size_t>(argOrder::EDGE_LIST)]  = &d_edge_list;
            args[static_cast<std::size_t>(argOrder::NODE_LIST)]  = &d_node_list;
            args[static_cast<std::size_t>(argOrder::P_IS_CROSS)] = &d_is_cross;
        }

        void set(
            CUdeviceptr& X0,
            CUdeviceptr& X1,
            CUdeviceptr& V0,
            CUdeviceptr& d_wall_index,
            CUdeviceptr& d_wall_table,
            CUdeviceptr& d_edge_list,
            CUdeviceptr& d_node_list,
            CUdeviceptr& d_is_cross,
            const codegen::DynamicFunc& bw_f
        ) noexcept {
            set(X0, X1, V0, d_wall_index, d_wall_table, d_edge_list, d_node_list, d_is_cross, bw_f.enable());
        }
    };

} // namespace codegen::boundary::rebounce

#endif // CODEGEN_BOUNDARY_INIT_H
