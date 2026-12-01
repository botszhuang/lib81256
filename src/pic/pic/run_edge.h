#ifndef PIC_PIC_RUN_EDGE_H
#define PIC_PIC_RUN_EDGE_H

#include "run_struct.h"
#include "run_helper.h"
#include "run_periodic_edge.h"
#include "hash_table/csr_class_gpu.h"
#include "codegen/boundary/init.h"
#include "codegen/weight/weight.h"

namespace edge {

template <typename T1>
struct run {
    bool has_periodic = false;
    bool has_rebounce = false;

    // Boundary & mesh device memory
    CUdeviceptr d_P_is_cross     = 0;
    size_t      P_is_cross_bytes = 0;

    CUdeviceptr d_periodic_edge_node_list = 0;
    CUdeviceptr d_periodic_shift_table    = 0;
    csr_hash_class_gpu d_periodic_edge_hash;

    CUdeviceptr d_rebounce_element_node_list = 0;
    csr_hash_class_gpu d_rebounce_edge_hash;

    csr_hash_class_gpu d_triangle_cell_hash;

    // Periodic boundary kernels (BP0, BP1) sharing BP_args
    codegen::boundary::periodic::func BP0{nullptr, false, "boundary_periodic_0"};
    codegen::boundary::periodic::func BP1{nullptr, false, "boundary_periodic_1"};
    std::vector<codegen::boundary::periodic::arg> BP_args;

    // Rebounce boundary kernels (BW0, BW1) sharing BW_args
    codegen::boundary::rebounce::func BW0{nullptr, false, "boundary_rebounce_0"};
    codegen::boundary::rebounce::func BW1{nullptr, false, "boundary_rebounce_1"};
    std::vector<codegen::boundary::rebounce::arg> BW_args;

    // Weight (charge deposition) kernels & args
    codegen::weight::func W{nullptr};
    std::vector<codegen::weight::arg> W_args;

    // Periodic edge kernels & args (for rho)
    periodic_edge::arg<T1, CUdeviceptr*> d_edge_periodic;

    // Launch configurations
    std::array<unsigned int, 3> periodic_boundary_threads{1, 1, 1};
    std::array<unsigned int, 3> periodic_boundary_blocks{1, 1, 1};
    std::array<unsigned int, 3> rebounce_boundary_threads{1, 1, 1};
    std::array<unsigned int, 3> rebounce_boundary_blocks{1, 1, 1};
    std::array<unsigned int, 3> weight_threads{1, 1, 1};
    std::array<unsigned int, 3> weight_blocks{1, 1, 1};

    run() = default;
    run(const run&) = delete;
    run& operator=(const run&) = delete;
    ~run() noexcept { free_noexcept(); }

    void init(
        CUmodule& m,
        Pic<T1>& g0,
        CUdeviceptr* d_X,
        CUdeviceptr* d_V,
        CUdeviceptr& d_charge,
        CUdeviceptr& d_triangle_nodes,
        CUdeviceptr& d_nodes,
        CUdeviceptr* d_rho,
        std::vector<CUdeviceptr>& d_periodic_node_color_indices,
        std::size_t num_steps,
        CUstream stream_Calc,
        CUstream stream_copy,
        CUstream stream_print
    );

    void apply_boundary(unsigned int i, CUstream stream_Calc);
    void deposit_density(unsigned int i, CUstream stream_Calc);
    void free_noexcept() noexcept;
    void free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print);
};

} // namespace edge

#endif // PIC_PIC_RUN_EDGE_H
