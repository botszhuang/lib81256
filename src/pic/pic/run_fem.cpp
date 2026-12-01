#include "run_fem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace fem::run {

namespace {

inline void warn_if_not_converged(
    int h_stop,
    int iter,
    int eff_max_iter,
    int& warn_cnt
) noexcept {
    if (eff_max_iter > 0 && h_stop == 0 && iter >= eff_max_iter && warn_cnt < 5) {
        std::fprintf(
            stderr,
            "[Warning] Jacobi true residual did not converge within %d iterations (warn %d/5).\n",
            eff_max_iter,
            ++warn_cnt
        );
    }
}

} // namespace

template <typename T1>
arg<T1>::arg(
    CUmodule& m,
    const Pic<T1>& g0,
    CUdeviceptr& d_triangle_nodes,
    CUdeviceptr& d_nodes,
    CUdeviceptr* d_rho_in,
    std::vector<CUdeviceptr>& d_periodic_node_color_indices,
    std::size_t num_steps,
    int max_iter,
    int chk_interval,
    CUstream stream_Calc,
    CUstream stream_copy,
    CUstream stream_print,
    bool enable
)
    : max_jacobi_iter(max_iter)
    , check_interval(std::max<int>(1, chk_interval))
{
    if (!enable || num_steps == 0 || g0.node_number == 0 || g0.triangle_nodes.size() < 3) {
        return;
    }

    active      = true;
    cell_N      = g0.triangle_nodes.size() / 3;
    node_N      = g0.node_number;
    free_node_N = g0.free_node_number;
    const size_t fixed_node_N = node_N - free_node_N;
    gss_stride  = codegen::fem::local_stiffness_matrix::cell_local_matrix_stride(std::size_t(3));
    warn_cnt    = 0;

    const bool has_free_nodes = (free_node_N > 0);
    eff_max_jacobi_iter = has_free_nodes ? max_jacobi_iter : 0;
    warm_start_bytes    = (has_free_nodes && num_steps > 1) ? (free_node_N * sizeof(T1)) : 0;

    cell_threads_per_block = g0.threads_per_block_fem_cell_N;
    cell_blocks_per_grid   = g0.blocks_per_grid_fem_cell_N;
    node_threads_per_block = g0.threads_per_block_node_N;
    node_blocks_per_grid   = g0.blocks_per_grid_node_N;

    try {
        LSM_f          = codegen::fem::local_stiffness_matrix::func(m, true);
        diag_f         = codegen::fem::diag::func(m, true);
        E_init_f       = codegen::fem::E::init::func(m, true);
        jacobi_res_f   = codegen::fem::jacobi::residual::func(m, true);
        jacobi_scale_f = codegen::fem::jacobi::update_phi::scale::func(m, has_free_nodes);
        jacobi_step_f  = codegen::fem::jacobi::update_phi::step::func(m, has_free_nodes);
        jacobi_check_f = codegen::fem::jacobi::update_phi::check::func(m, has_free_nodes);
        E_f            = codegen::fem::E::func(m, true);

        jacobi_res_args.resize(num_steps);
        jacobi_scale_args.resize(num_steps);
        jacobi_step_args.resize(num_steps);
        jacobi_check_args.resize(num_steps);
        E_args.resize(num_steps);

        phi_buffer.resize(num_steps);
        d_phi.assign(num_steps, 0);
        phi_event.resize(num_steps);

        cell_E_buffer.resize(num_steps);
        d_cell_E.assign(num_steps, 0);
        cell_E_event.resize(num_steps);

        init_and_zero_devptr(d_gss,     cell_N * sizeof(T1) * gss_stride);
        init_and_zero_devptr(d_v01v02,  cell_N * sizeof(T1) * 4);
        init_and_zero_devptr(d_diag,    node_N * sizeof(T1));
        init_and_zero_devptr(d_res,     node_N * sizeof(T1));
        init_and_zero_devptr(d_b_scale, sizeof(T1));
        init_and_zero_devptr(d_stop,    sizeof(int));

        d_rho.assign(d_rho_in, d_rho_in + num_steps);

        const std::vector<T1> zero_nodes(node_N, static_cast<T1>(0));
        for (std::size_t s = 0; s < num_steps; ++s) {
            init_buffer<T1>(phi_buffer[s], zero_nodes);
            api::memsetZero(phi_buffer[s].d, phi_buffer[s].bytes, stream_Calc);
            d_phi[s] = phi_buffer[s].d;

            if (fixed_node_N > 0 && g0.phi.size() == fixed_node_N) {
                const CUdeviceptr d_phi_fixed = d_phi[s] + static_cast<CUdeviceptr>(free_node_N * sizeof(T1));
                api::copy_to_device(d_phi_fixed, g0.phi.data(), fixed_node_N * sizeof(T1), stream_Calc);
            }
        }

        const std::vector<T1> zero_cell_E(cell_N * g0.dimension, static_cast<T1>(0));
        for (std::size_t s = 0; s < num_steps; ++s) {
            init_buffer<T1>(cell_E_buffer[s], zero_cell_E);
            api::memsetZero(cell_E_buffer[s].d, cell_E_buffer[s].bytes, stream_Calc);
            d_cell_E[s] = cell_E_buffer[s].d;
        }

        LSM_args.set(d_triangle_nodes, d_nodes, d_gss);
        diag_args.set(d_triangle_nodes, d_gss, d_diag, diag_f);
        E_init_args.set(d_triangle_nodes, d_nodes, d_v01v02, E_init_f);

        for (std::size_t s = 0; s < num_steps; ++s) {
            jacobi_res_args[s].set(d_triangle_nodes, d_phi[s], d_gss, d_res, jacobi_res_f);
            jacobi_scale_args[s].set(d_rho[s], d_b_scale, jacobi_scale_f);
            jacobi_step_args[s].set(d_phi[s], d_rho[s], d_res, d_diag, jacobi_step_f);
            jacobi_check_args[s].set(d_phi[s], d_rho[s], d_res, d_diag, d_b_scale, d_stop, jacobi_check_f);

            E_args[s].set(
                d_triangle_nodes,
                d_phi[s],
                d_v01v02,
                d_cell_E[s],
                E_f
            );
        }

        d_diag_periodic = periodic_edge::arg<T1, CUdeviceptr>(m, g0, 1, d_diag, d_periodic_node_color_indices);
        d_res_periodic  = periodic_edge::arg<T1, CUdeviceptr>(m, g0, 1, d_res,  d_periodic_node_color_indices);
        res_zero_bytes  = (d_res_periodic.count > 0 ? node_N : free_node_N) * sizeof(T1);

        api::launch_kernel(LSM_f,    cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, LSM_args.args);
        api::launch_kernel(diag_f,   cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, diag_args.args);
        api::launch_kernel(E_init_f, cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, E_init_args.args);
        d_diag_periodic.apply(0, stream_Calc);

        h_fixed_rhs_scale = static_cast<T1>(0);
        bool has_nonzero_fixed_phi = false;
        for (const auto& v : g0.phi) {
            if (std::abs(static_cast<double>(v)) > 0.0) {
                has_nonzero_fixed_phi = true;
                break;
            }
        }
        if (has_free_nodes && fixed_node_N > 0 && has_nonzero_fixed_phi && !jacobi_res_args.empty()) {
            api::memsetZero(d_res, res_zero_bytes, stream_Calc);
            api::launch_kernel(jacobi_res_f, cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, jacobi_res_args[0].args);
            d_res_periodic.apply(0, stream_Calc);

            api::memsetZero(d_b_scale, sizeof(T1), stream_Calc);
            void* fixed_scale_args[] = { &d_res, &d_b_scale };
            api::launch_kernel(jacobi_scale_f, node_blocks_per_grid, node_threads_per_block, 0, stream_Calc, fixed_scale_args);
            api::copy_to_host(&h_fixed_rhs_scale, d_b_scale, sizeof(T1), stream_Calc);
        }

        api::streamSynchronize(stream_Calc);

        create_Event(phi_event.data(), static_cast<unsigned int>(phi_event.size()));
        for (std::size_t s = 0; s < phi_event.size(); ++s) {
            api::eventRecord(phi_event[s].calc,  stream_Calc);
            api::eventRecord(phi_event[s].copy,  stream_copy);
            api::eventRecord(phi_event[s].print, stream_print);
        }

        create_Event(cell_E_event.data(), static_cast<unsigned int>(cell_E_event.size()));
        for (std::size_t s = 0; s < cell_E_event.size(); ++s) {
            api::eventRecord(cell_E_event[s].calc,  stream_Calc);
            api::eventRecord(cell_E_event[s].copy,  stream_copy);
            api::eventRecord(cell_E_event[s].print, stream_print);
        }
    } catch (...) {
        free_noexcept();
        throw;
    }
}

template <typename T1>
void arg<T1>::free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print) {
    (void)stream_Calc;
    (void)stream_copy;
    (void)stream_print;

    if (!active) {
        return;
    }

    if (auto p = std::exchange(d_gss, 0)) api::memFree(p);
    if (auto p = std::exchange(d_v01v02, 0)) api::memFree(p);
    if (auto p = std::exchange(d_diag, 0)) api::memFree(p);
    if (auto p = std::exchange(d_res, 0)) api::memFree(p);
    if (auto p = std::exchange(d_b_scale, 0)) api::memFree(p);
    if (auto p = std::exchange(d_stop, 0)) api::memFree(p);

    d_rho.clear();

    for (auto& b : phi_buffer) { free_buffer(b); }
    phi_buffer.clear();
    d_phi.assign(1, 0);

    for (auto& b : cell_E_buffer) { free_buffer(b); }
    cell_E_buffer.clear();
    d_cell_E.clear();

    jacobi_res_args.clear();
    jacobi_scale_args.clear();
    jacobi_step_args.clear();
    jacobi_check_args.clear();
    E_args.clear();

    for (auto& e : phi_event) { destroy_Event(e); }
    phi_event.clear();

    for (auto& e : cell_E_event) { destroy_Event(e); }
    cell_E_event.clear();

    d_diag_periodic.free();
    d_res_periodic.free();

    active = false;
}

template <typename T1>
void arg<T1>::calculate_E(unsigned int current_step, CUstream stream_Calc) {
    const std::size_t prev_step = (current_step + d_phi.size() - 1) % d_phi.size();
    api::copy_d2d(d_phi[current_step], d_phi[prev_step], warm_start_bytes, stream_Calc);
    api::copy_to_device(d_b_scale, &h_fixed_rhs_scale, sizeof(T1), stream_Calc);
    api::launch_kernel(
        jacobi_scale_f,
        node_blocks_per_grid,
        node_threads_per_block,
        0,
        stream_Calc,
        jacobi_scale_args[current_step].args
    );

    int iter = 0;
    h_stop = 0;

    while (iter < eff_max_jacobi_iter && h_stop == 0) {
        const int batch_len = std::min<int>(check_interval, eff_max_jacobi_iter - iter);

        for (int b_idx = 0; b_idx < batch_len - 1; ++b_idx) {
            api::memsetZero(d_res, res_zero_bytes, stream_Calc);
            api::launch_kernel(jacobi_res_f, cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, jacobi_res_args[current_step].args);
            d_res_periodic.apply(0, stream_Calc);
            api::launch_kernel(jacobi_step_f, node_blocks_per_grid, node_threads_per_block, 0, stream_Calc, jacobi_step_args[current_step].args);
        }

        api::memsetZero(d_res, res_zero_bytes, stream_Calc);
        api::launch_kernel(jacobi_res_f, cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, jacobi_res_args[current_step].args);
        d_res_periodic.apply(0, stream_Calc);

        api::memsetD32(d_stop, 1u, 1, stream_Calc);
        api::launch_kernel(jacobi_check_f, node_blocks_per_grid, node_threads_per_block, 0, stream_Calc, jacobi_check_args[current_step].args);

        iter += batch_len;

        api::copy_to_host(&h_stop, d_stop, sizeof(int), stream_Calc);
        api::streamSynchronize(stream_Calc);
    }

    warn_if_not_converged(h_stop, iter, eff_max_jacobi_iter, warn_cnt);
    api::launch_kernel(E_f, cell_blocks_per_grid, cell_threads_per_block, 0, stream_Calc, E_args[current_step].args);
}

template struct arg<float>;
template struct arg<double>;

} // namespace fem::run
