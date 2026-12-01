#ifndef CODEGEN_TOOLKIT_READ_PARTICLE_H
#define CODEGEN_TOOLKIT_READ_PARTICLE_H

#include "llvm_ir.h" 

namespace codegen::particle {

    inline llvm::Value * get( 
        llvm::IRBuilder<> &b ,
        llvm::Type * vecTy ,
        llvm::Value * in_ptr ,
        llvm::Value * index ,
        llvm::StringRef tag 
    ) {

        auto ptr = b.CreateInBoundsGEP(vecTy, in_ptr, index, tag.str() + "_ptr");
        return b.CreateLoad(vecTy, ptr, tag.str() + "_vec");
    }

    inline void store( 
        llvm::IRBuilder<> &b ,
        llvm::Type * vecTy ,
        llvm::Value * new_ptr ,
        llvm::Value * index ,
        llvm::Value * target ,
        llvm::StringRef tag 
    ) {
        
        auto out_ptr_gep = b.CreateInBoundsGEP(vecTy, new_ptr, index, "out_" + tag.str() + "_ptr");
        b.CreateStore(target, out_ptr_gep); 
    }

}

namespace codegen::velocity {

    inline llvm::Value * get( 
        llvm::IRBuilder<> &b ,
        llvm::Type * vecTy ,
        llvm::Value * new_ptr ,
        llvm::Value * index ,
        llvm::StringRef tag 
    ) {
        return codegen::particle::get(b, vecTy, new_ptr, index, tag);
    } 

    inline void store( 
        llvm::IRBuilder<> &b ,
        llvm::Type * vecTy ,
        llvm::Value * new_ptr ,
        llvm::Value * index ,
        llvm::Value * target ,
        llvm::StringRef tag 
    ) {
        
        codegen::particle::store(b, vecTy, new_ptr, index, target, tag);
    }

}

#endif