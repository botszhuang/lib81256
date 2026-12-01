#ifndef CODEGEN_FEM_LOCAL_STIFFNESS_MATRIX_H
#define CODEGEN_FEM_LOCAL_STIFFNESS_MATRIX_H

#include "mapToLLVMtype.h"
#include "codegen/toolkit/toolkit.h"


namespace codegen::fem::local_stiffness_matrix {

    template <typename T>
    constexpr T cell_local_matrix_stride(T vertex_N_per_cell) noexcept {
        return vertex_N_per_cell * vertex_N_per_cell + 1;
    }

  
    enum class argOrder {
        CELL_ID = 0 ,
        VERTICES_POSITION_LIST ,
        LOCAL_STIFFNESS_MATRIX ,
        TOTAL
    };

    struct vars {
        llvm::Module &m ;
        std::string func_name ;
        myUint veritice_dim ;
        myUint veritice_N_per_cell ;
        mySize_t cell_N ;
        myUint unroll_N ;
        std::array<unsigned int, 3> threads_per_block ; 
        std::array<unsigned int, 3> blocks_per_grid ; 
        llvm::Type * doubleTy ;          
        llvm::Type * intTy ;
        myUint batch_size = 4; // 每次處理的元素數量
    };

    void codegen( vars * args );

    struct func : public codegen::DynamicFunc {
        explicit func(CUmodule m = nullptr, bool enable = true)
            : codegen::DynamicFunc("local_stiffness_matrix", m, enable) {}
    };

    struct arg {
        void * args [static_cast<std::size_t>(argOrder::TOTAL)]{};
        void set (
            CUdeviceptr &cell_id, 
            CUdeviceptr &vertices_position_list, 
            CUdeviceptr &local_stiffness_matrix
        ){
            args[static_cast<std::size_t>(argOrder::CELL_ID)] = &cell_id;
            args[static_cast<std::size_t>(argOrder::VERTICES_POSITION_LIST)] = &vertices_position_list;
            args[static_cast<std::size_t>(argOrder::LOCAL_STIFFNESS_MATRIX)] = &local_stiffness_matrix;
        }
    };

}

#endif // CODE_FEM_LOCAL_STIFFNESS_MATRIX_H