#include "toolkit/triangle.h"
#include "mapToLLVMtype.h"
#include "loop.h"
#include <cstdint>
#include "codegen/triangle/codegen.h"


namespace codegen::cell_area::triangle {

struct func_struct {
    llvm::Value * cell_ptr ;
    llvm::Value * cell_area_ptr ;
    llvm::Value * vertex_position_ptr ;  
    llvm::Type * doubleTy;
    llvm::Type * intTy;
};

inline void func1 ( llvm::IRBuilder<> &b , func_struct * c0 , llvm::Value * cell_idx)
{
    
    std::vector<llvm::Value *> v = codegen::triangle::position (
        b,
        c0->cell_ptr,
        c0->vertex_position_ptr,
        cell_idx,
        c0->doubleTy,
        c0->intTy
    ) ;           

    auto S_val = codegen::triangle::area(b, v[0], v[1], v[2]);
    auto S_ptr = b.CreateGEP( c0->doubleTy, c0->cell_area_ptr , cell_idx );

    b.CreateStore( S_val , S_ptr ); 
} // func1

void codegen( vars * c0 ) 
{

    llvm::LLVMContext &ctx = c0->m.getContext();
    llvm::IRBuilder<> b(ctx);

    std::vector<llvm::Type*>  funcInputTys ( static_cast<std::size_t>(argOrder::TOTAL), global_memory_ptr(b) );
    
    auto funcTy = llvm::FunctionType::get(b.getVoidTy(), funcInputTys, false);   
    auto func   = llvm::Function::Create(funcTy, LLVMextlink, c0->func_name, c0->m);
    func->setCallingConv(llvm::CallingConv::PTX_Kernel);

    func_struct g {
        .cell_ptr      = func->getArg((int)(argOrder::CELL_ID)),
        .cell_area_ptr = func->getArg((int)(argOrder::CELL_AREA)),
        .vertex_position_ptr = func->getArg((int)(argOrder::NODE_POSITION)),
        .doubleTy = c0->doubleTy,
        .intTy = mapToLLVMtype(c0->cells_N, ctx)
    };

    loop::vars l00 {
        .b = b,
        .N_particle = c0->cells_N,
        .threads_per_block = c0->threads_per_block,
        .blocks_per_grid = c0->blocks_per_grid,
        .unroll_N = c0->unroll_N,
        .kernel_body_func = [&](llvm::IRBuilder<> &builder, llvm::Value *idx) {
            func1(builder, &g, idx); // The only unique part!
        }
    };
    auto * entry_bb = llvm::BasicBlock::Create(ctx, "entry", func);
    loop::codegen( &l00 , entry_bb );

    b.CreateRetVoid();

} // codegen
} 


