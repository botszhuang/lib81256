#include "run_edge.h"
#include <cstdint>

namespace edge {

template <typename T1>
void run<T1>::init(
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
) {
    (void)stream_Calc;
    (void)stream_copy;
    (void)stream_print;

    has_periodic = !g0.periodic_edge_node_list.empty();
    has_rebounce = !g0.rebounce_edge_node_list.empty();

    periodic_boundary_threads = g0.periodic_boundary_threads;
    periodic_boundary_blocks  = g0.periodic_boundary_blocks;
    rebounce_boundary_threads = g0.rebounce_boundary_threads;
    rebounce_boundary_blocks  = g0.rebounce_boundary_blocks;
    weight_threads            = g0.weight_threads;
    weight_blocks             = g0.weight_blocks;

    BP0 = codegen::boundary::periodic::func(m, has_periodic, "boundary_periodic_0");
    BP1 = codegen::boundary::periodic::func(m, has_periodic, "boundary_periodic_1");
    BW0 = codegen::boundary::rebounce::func(m, has_rebounce, "boundary_rebounce_0");
    BW1 = codegen::boundary::rebounce::func(m, has_rebounce, "boundary_rebounce_1");
    W   = codegen::weight::func(m);

    d_triangle_cell_hash = csr_hash_class_gpu(g0.triangle_cell_hash);

    P_is_cross_bytes = g0.particle_number * sizeof(uint8_t);
    if (P_is_cross_bytes > 0 && (has_periodic || has_rebounce)) {
        init_and_zero_devptr(d_P_is_cross, P_is_cross_bytes);
    }

    if (has_periodic) {
        d_periodic_edge_hash = csr_hash_class_gpu(g0.periodic_edge_hash);
        init_const_dev_with_vec(d_periodic_edge_node_list, g0.periodic_edge_node_list);
        init_const_dev_with_vec(d_periodic_shift_table,    g0.periodic_edge_shift_vectors);
    }

    if (has_rebounce) {
        d_rebounce_edge_hash = csr_hash_class_gpu(g0.rebounce_edge_hash);
        init_const_dev_with_vec(d_rebounce_element_node_list, g0.rebounce_edge_node_list);
    }

    BP_args.resize(num_steps);
    BW_args.resize(num_steps);
    W_args.resize(num_steps);

    for (std::size_t s = 0; s < num_steps; ++s) {
        const std::size_t prev = (num_steps - 1) - s;

        BP_args[s].set(
            d_X[prev],
            d_X[s],
            d_periodic_edge_hash.index,
            d_periodic_edge_hash.table,
            d_periodic_shift_table,
            d_periodic_edge_node_list,
            d_nodes,
            d_P_is_cross,
            has_periodic
        );

        BW_args[s].set(
            d_X[prev],
            d_X[s],
            d_V[prev],
            d_rebounce_edge_hash.index,
            d_rebounce_edge_hash.table,
            d_rebounce_element_node_list,
            d_nodes,
            d_P_is_cross,
            has_rebounce
        );

        W_args[s].set(
            d_X[s],
            d_charge,
            d_triangle_cell_hash.index,
            d_triangle_cell_hash.table,
            d_triangle_nodes,
            d_nodes,
            d_rho[s]
        );
    }

    d_edge_periodic = periodic_edge::arg<T1, CUdeviceptr*>(
        m, g0, num_steps, d_rho, d_periodic_node_color_indices
    );
}

template <typename T1>
void run<T1>::apply_boundary(unsigned int i, CUstream stream_Calc) {
    if (!has_periodic && !has_rebounce) return;

    api::memsetZero(d_P_is_cross, P_is_cross_bytes, stream_Calc);
    if (has_periodic) api::launch_kernel(BP0, periodic_boundary_blocks, periodic_boundary_threads, 0, stream_Calc, BP_args[i].args);
    if (has_rebounce) api::launch_kernel(BW0, rebounce_boundary_blocks, rebounce_boundary_threads, 0, stream_Calc, BW_args[i].args);
    if (has_periodic) api::launch_kernel(BP1, periodic_boundary_blocks, periodic_boundary_threads, 0, stream_Calc, BP_args[i].args);
    if (has_rebounce) api::launch_kernel(BW1, rebounce_boundary_blocks, rebounce_boundary_threads, 0, stream_Calc, BW_args[i].args);
}

template <typename T1>
void run<T1>::deposit_density(unsigned int i, CUstream stream_Calc) {
    api::launch_kernel(W, weight_blocks, weight_threads, 0, stream_Calc, W_args[i].args);
    d_edge_periodic.apply(i, stream_Calc);
}

template <typename T1>
void run<T1>::free_noexcept() noexcept {
    BP_args.clear();
    BW_args.clear();
    W_args.clear();

    if (d_P_is_cross)                 { (void)cuMemFree(d_P_is_cross);                 d_P_is_cross = 0; }
    if (d_periodic_edge_node_list)    { (void)cuMemFree(d_periodic_edge_node_list);    d_periodic_edge_node_list = 0; }
    if (d_periodic_shift_table)       { (void)cuMemFree(d_periodic_shift_table);       d_periodic_shift_table = 0; }
    if (d_rebounce_element_node_list) { (void)cuMemFree(d_rebounce_element_node_list); d_rebounce_element_node_list = 0; }

    d_periodic_edge_hash.free_noexcept();
    d_rebounce_edge_hash.free_noexcept();
    d_triangle_cell_hash.free_noexcept();
    d_edge_periodic.free();
}

template <typename T1>
void run<T1>::free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print) {
    (void)stream_Calc;
    (void)stream_copy;
    (void)stream_print;

    BP_args.clear();
    BW_args.clear();
    W_args.clear();

    if (d_P_is_cross)                 { api::memFree(d_P_is_cross);                 d_P_is_cross = 0; }
    if (d_periodic_edge_node_list)    { api::memFree(d_periodic_edge_node_list);    d_periodic_edge_node_list = 0; }
    if (d_periodic_shift_table)       { api::memFree(d_periodic_shift_table);       d_periodic_shift_table = 0; }
    if (d_rebounce_element_node_list) { api::memFree(d_rebounce_element_node_list); d_rebounce_element_node_list = 0; }

    d_periodic_edge_hash.free();
    d_rebounce_edge_hash.free();
    d_triangle_cell_hash.free();
    d_edge_periodic.free();
}

template struct run<float>;
template struct run<double>;

} // namespace edge
