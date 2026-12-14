#include "run.h"
#include <cstdio>
#include <cstdlib>
#include "boundary/periodic.h"
#include "boundary/rebounce.h"
#include "weight/codegen.h"
#include "periodic_sum/codegen.h"
#include "fem/codegen/all.h"

namespace pic {

template <typename T1>
std::string codegen(
    doggo_pipi<T1> &g0,
    spatial_virtual_grid::vGridConfig<T1> &config,
    bool is_probe
) {
    auto gpu_ctx = std::make_unique<llvm::LLVMContext>();
    // Pass 1 使用 "gpu_mod_probe" 讓 api::gpu_meta_data 自動省略 .maxntid；Pass 2 使用 "gpu_mod" 完整寫入
    auto m = std::make_unique<llvm::Module>(is_probe ? "gpu_mod_probe" : "gpu_mod", *gpu_ctx);

    m->setTargetTriple(llvm::Triple("nvptx64-nvidia-cuda"));
    m->setDataLayout("e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64");

    generate_ptx_parameter_Struct Target_Machine_Params;
    Target_Machine_Params.cpu      = g0.SM_version.c_str();
    Target_Machine_Params.features = "";
    Target_Machine_Params.options  = llvm::TargetOptions();

    const unsigned int unroll_N = 4;

    if (g0.particle_number > 0) {
        leapfrog::codegen<T1>(*m, g0, unroll_N);
        if (g0.accelerate_type == "const_q_mass") {
            acc::codegen_const_q_mass<T1>(*m, g0, config);
        }
    }

    const size_t cell_N = g0.triangle_nodes.size() / 3;
    const auto doubleTy = mapToLLVMtype(T1(0), m->getContext());
    const auto intTy    = mapToLLVMtype(size_t(0), m->getContext());

    // --- Boundary / Weight / Periodic Sum code generation ---
    boundary::codegen::rebounce(*m, g0, config, doubleTy, intTy);
    weight::codegen            (*m, g0, config, doubleTy, intTy);
    boundary::codegen::periodic(*m, g0, config, doubleTy, intTy);
    periodic_sum::codegen      (*m, g0, doubleTy, intTy);

    // --- FEM code generation ---
    fem::codegen::lsm<T1>       (*m, g0, cell_N, doubleTy, intTy);
    fem::codegen::diag<T1>      (*m, g0, cell_N, doubleTy, intTy);
    fem::codegen::jacobi_res<T1>(*m, g0, cell_N, doubleTy, intTy);
    fem::codegen::V01V02<T1>    (*m, g0, cell_N, doubleTy, intTy);
    fem::codegen::e_field<T1>   (*m, g0, cell_N, doubleTy, intTy);
    fem::codegen::update_phi<T1>(*m, g0, doubleTy);

    // --- Subtract Q0 ---
    if (g0.has_background_Q0) { subtract_Q0::codegen<T1>(*m, g0, unroll_N); }

    // 僅在最終 Pass 2 印出特化後的 LLVM IR (避免開啟 PRINT_LLVM_IR 時重複印兩遍)
    if (!is_probe && g0.PRINT_LLVM_IR) { print_module(*m); }
    verify_module(*m);

    link_libdevice(*m, g0.libdevice_path);
    init_ptx_generator();
    auto ptxCode = ptx_generator(*m, Target_Machine_Params);
    return ptxCode;
}

template std::string codegen(doggo_pipi<float> &g0, spatial_virtual_grid::vGridConfig<float> &config, bool is_probe);
template std::string codegen(doggo_pipi<double> &g0, spatial_virtual_grid::vGridConfig<double> &config, bool is_probe);

} // namespace pic
