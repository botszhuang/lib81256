#include "run.h"

namespace pic {

template <typename T1>
std::string codegen(Pic<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config) {

    auto gpu_ctx = std::make_unique<llvm::LLVMContext>();
    auto m = std::make_unique<llvm::Module>("gpu_mod", *gpu_ctx);

    m->setTargetTriple(llvm::Triple("nvptx64-nvidia-cuda"));
    m->setDataLayout("e-i64:64-i128:128-v16:16-v32:32-n16:32:64");

    generate_ptx_parameter_Struct Target_Machine_Params;
    Target_Machine_Params.cpu = g0.SM_version.c_str();
    Target_Machine_Params.features = "";
    Target_Machine_Params.options = llvm::TargetOptions();

    const unsigned int unroll_N = 4;

    if (g0.particle_number > 0) {
        codegen_leapfrog<T1>(*m, g0, unroll_N);
        if (g0.accelerate_type == "const_q_mass") {
            codegen_accelerate_const_q_mass<T1>(*m, g0, config);
        }
    }
    codegen_edge<T1>(*m, g0, config);
    codegen_fem<T1>(*m, g0);

    print_module(*m);
    verify_module(*m);

    link_libdevice(*m, g0.libdevice_path);
    init_ptx_generator();
    auto ptxCode = ptx_generator(*m, Target_Machine_Params);
    return ptxCode;
}

template std::string codegen(Pic<float> &g0, spatial_virtual_grid::vGridConfig<float> &config);
template std::string codegen(Pic<double> &g0, spatial_virtual_grid::vGridConfig<double> &config);

} // namespace pic
