#include "spatial_virtual_grid.h"

namespace spatial_virtual_grid::llvm_ir {

    llvm::Value * read_2d_element(
        llvm::IRBuilder<>& b, 
        llvm::Type* myType,
        llvm::Value* table_ptr,
        llvm::Value* idx,
        const unsigned int vecType_N,
        const char * gep_label,
        const char * load_label )
    {
        // 使用 vecType 進行 GEP，確保 offset 是 index * < 2 x myType >
        auto vecType = llvm::FixedVectorType::get(myType, vecType_N);
        auto elem_ptr = b.CreateInBoundsGEP(vecType, table_ptr, idx, gep_label);
        return b.CreateLoad(vecType, elem_ptr, load_label);
    }

    llvm::Value * read_2d_edge_indices( llvm::IRBuilder<>& b, llvm::Type* intTy, llvm::Value* table_ptr, llvm::Value* edge_idx){
        return read_2d_element(b, intTy, table_ptr, edge_idx, 2, "e_ptr", "edge_indices");
    }

    llvm::Value * read_2d_node_position( llvm::IRBuilder<>& b, llvm::Type* doubleTy, llvm::Value* table_ptr, llvm::Value* node_idx){
        return read_2d_element(b, doubleTy, table_ptr, node_idx, 2, "node_ptr", "node_coords");
    }



}
