#ifndef PIC_RUN_H
#define PIC_RUN_H
#include <filesystem>
#include "api/api.h"
#include "pic/class.h"
#include "pic/class/func.h"
#include "codegen/accelerate/init.h"
#include "codegen/leapfrog/init.h"
#include "codegen/boundary/init.h"
#include "codegen/weight/codegen.h"
#include "codegen/fem/fem.h"
#include "hash_table/spatial_virtual_grid.h"
#include "hash_table/csr_class_gpu.h"

#include "queue.h"

#include "run_periodic_edge.h"
#include "run_fem.h"
#include "run_edge.h"
#include "run_XAV.h"
#include "run_rho.h"
#include "run_particle_runtime.h"

namespace pic {

template <typename T1>
std::string codegen(Pic<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config);

template <typename T1>
void run(Pic<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config, std::string ptxCode);

template <typename T1>
void init_leapfrog(
    Pic<T1> &g0,
    Buffer<T1> * X_array,
    Buffer<T1> * V_array,
    Buffer<T1> * A_array,
    rho::arg<T1> & rho_buf,
    edge::run<T1> & edge,
    fem::run::arg<T1> & fem,
    streamEventStruct & X_event,
    streamEventStruct & V_event,
    streamEventStruct & A_event,
    CUstream & stream_calc,
    CUstream & stream_copy,
    CUstream & stream_print,
    codegen::leapfrog::X::func & V0_func,
    accelerate::acc & acc,
    ::pic_func::AsyncPrintStatus & io_status
);

template <typename T1>
void codegen_accelerate_const_q_mass(
    llvm::Module &m,
    Pic<T1> &g0,
    const spatial_virtual_grid::vGridConfig<T1> &config
);

template <typename T1, typename configClass>
void codegen_edge(llvm::Module &m, Pic<T1> &g0, const configClass &config);

template <typename T1>
void codegen_fem(llvm::Module &m, Pic<T1> &g0);

template <typename T1, typename configClass>
void codegen_leapfrog(llvm::Module& m, const configClass& g0, unsigned int unroll_N);

} // namespace pic

#endif // PIC_RUN_H
