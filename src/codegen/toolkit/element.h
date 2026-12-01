#ifndef TOOLKIT_ELEMENT_H
#define TOOLKIT_ELEMENT_H
#include "llvm_ir.h"

namespace codegen::element {
    inline auto indices (
            llvm::IRBuilder<> &b,
            llvm::Value * cell_ptr ,
            llvm::Value * index ,
            uint32_t vertex_per_cell ,
            llvm::Type * intTy
        ) {

        auto *indexTy = index->getType();    
        auto *vecTy = llvm::FixedVectorType::get(intTy, vertex_per_cell);
        auto *base_offset = b.CreateMul(index, llvm::ConstantInt::get(indexTy, vertex_per_cell));
        auto *base_ptr = b.CreateGEP(intTy, cell_ptr, base_offset);

        const llvm::DataLayout &DL = b.GetInsertBlock()->getModule()->getDataLayout();
        llvm::Align elem_align = DL.getABITypeAlign(intTy);
        
        return b.CreateAlignedLoad(vecTy, base_ptr, elem_align, "cell_vec");

    }

    inline auto indices (
            llvm::IRBuilder<> &b,
            llvm::Value * cell_ptr ,
            llvm::Value * index ,
            uint32_t vertex_per_cell 
        ) {

        return indices(b, cell_ptr, index, vertex_per_cell, index->getType());

    }

}


#endif // TOOLKIT_ELEMENT_H
