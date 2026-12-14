#ifndef PIC_FEM_PARTS_JACOBI_UPDATE_PHI_H
#define PIC_FEM_PARTS_JACOBI_UPDATE_PHI_H

#include "jacobi_step.h"
#include "jacobi_check.h"

namespace pic::fem::codegen {

template <typename T1>
inline void update_phi(llvm::Module &m, const doggo_pipi<T1> &g0,
                       llvm::Type *doubleTy) {
    puts("-------- [ codegen : fem jacobi update_phi (step / check) ] ---------");
    jacobi_step(m, g0, doubleTy);
    jacobi_check(m, g0, doubleTy);
}

} // namespace pic::fem::codegen

#endif // PIC_FEM_PARTS_JACOBI_UPDATE_PHI_H
