#ifndef TOOLKIT_TRIANGLE_H
#define TOOLKIT_TRIANGLE_H

#include "vector.h"
#include "element.h"

namespace codegen::triangle {
    
    inline llvm::Value * twoTimesArea ( llvm::IRBuilder<> &b, llvm::Value * P , llvm::Value * V1 , llvm::Value * V2 ) {       
        llvm::Value * PV1 = b.CreateFSub(P, V1, "PV1");
        llvm::Value * PV2 = b.CreateFSub(P, V2, "PV2");
        auto area_tmp = codegen::vector::cross_product_2D(b, PV1, PV2);
        return b.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, area_tmp);
    }

    inline llvm::Value * area ( llvm::IRBuilder<> &b, llvm::Value * P , llvm::Value * V1 , llvm::Value * V2 ) {
        llvm::Value * A = twoTimesArea(b, P, V1, V2);
        llvm::Type * scalarType = A->getType();
        llvm::Value * half = llvm::ConstantFP::get(scalarType, 0.5);
        return b.CreateFMul(A, half, "triangle_area");
    }

    inline auto indices ( llvm::IRBuilder<> &b, llvm::Value * cell_ptr , llvm::Value * index , llvm::Type * v_index_type ) {

        return codegen::element::indices ( b, cell_ptr , index , 3, v_index_type ) ;
    }

    inline std::vector<llvm::Value *> position(
        llvm::IRBuilder<> &b,
        llvm::Value *vertex_indices,
        llvm::Value *Vertices_position_list_ptr,
        llvm::Type *doubleTy
    ) {
        constexpr uint32_t vertex_N = 3;
        constexpr uint32_t vertex_dim = 2;
        
        // 每個頂點是 2D 座標 (<2 x double>)，長度需傳入 vertex_dim (2)
        auto *vecTy = llvm::FixedVectorType::get(doubleTy, vertex_dim);

        std::vector<llvm::Value *> p_vec(vertex_N);
        for (uint32_t i = 0; i < vertex_N; ++i) {
            auto * idx = b.CreateExtractElement(vertex_indices, i);
            auto * ptr = b.CreateGEP(vecTy, Vertices_position_list_ptr, idx);
            p_vec[i] = b.CreateLoad(vecTy, ptr, "vertices" + std::to_string(i));
        }
        return p_vec;
    }
    
    inline std::vector<llvm::Value *> position(
        llvm::IRBuilder<> &b,
        llvm::Value *cell_ptr,
        llvm::Value *Vertices_position_list_ptr,
        llvm::Value *cell_index,
        llvm::Type *doubleTy,
        llvm::Type *intTy
    ) {
        constexpr uint32_t vertex_N = 3;
        constexpr uint32_t vertex_dim = 2;
        
        // 每個頂點是 2D 座標 (<2 x double>)，長度需傳入 vertex_dim (2)
        auto *vecTy = llvm::FixedVectorType::get(doubleTy, vertex_dim);
        
        auto *vertex_indices = indices(b, cell_ptr, cell_index, intTy);

        std::vector<llvm::Value *> p_vec(vertex_N);
        for (uint32_t i = 0; i < vertex_N; ++i) {
            auto * idx = b.CreateExtractElement(vertex_indices, i);
            auto * ptr = b.CreateGEP(vecTy, Vertices_position_list_ptr, idx);
            p_vec[i] = b.CreateLoad(vecTy, ptr, "vertices" + std::to_string(i));
        }
        return p_vec;
    }
}

#endif // TOOLKIT_TRIANGLE_H