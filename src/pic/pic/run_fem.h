#ifndef PIC_RUN_FEM_H
#define PIC_RUN_FEM_H

#include <array>
#include <cstddef>
#include <utility>
#include <vector>
#include "codegen/fem/fem.h"
#include "run_struct.h"
#include "run_helper.h"
#include "run_periodic_edge.h"

namespace fem::run {

template <typename T1>
struct arg {
    bool active = false;

    codegen::fem::local_stiffness_matrix::func LSM_f{nullptr, false};
    codegen::fem::local_stiffness_matrix::arg  LSM_args{};

    codegen::fem::diag::func diag_f{nullptr, false};
    codegen::fem::diag::arg  diag_args{};

    codegen::fem::E::init::func E_init_f{nullptr, false};
    codegen::fem::E::init::arg  E_init_args{};

    codegen::fem::jacobi::residual::func             jacobi_res_f{nullptr, false};
    std::vector<codegen::fem::jacobi::residual::arg> jacobi_res_args;

    codegen::fem::jacobi::update_phi::scale::func jacobi_scale_f{nullptr, false};
    codegen::fem::jacobi::update_phi::step::func  jacobi_step_f{nullptr, false};
    codegen::fem::jacobi::update_phi::check::func jacobi_check_f{nullptr, false};

    std::vector<codegen::fem::jacobi::update_phi::scale::arg> jacobi_scale_args;
    std::vector<codegen::fem::jacobi::update_phi::step::arg>  jacobi_step_args;
    std::vector<codegen::fem::jacobi::update_phi::check::arg> jacobi_check_args;

    codegen::fem::E::func             E_f{nullptr, false};
    std::vector<codegen::fem::E::arg> E_args;

    std::vector<Buffer<T1>>        phi_buffer;
    std::vector<CUdeviceptr>       d_phi{0};
    std::vector<streamEventStruct> phi_event;

    std::vector<Buffer<T1>>        cell_E_buffer;
    std::vector<CUdeviceptr>       d_cell_E;
    std::vector<streamEventStruct> cell_E_event;

    CUdeviceptr d_gss     = 0;
    CUdeviceptr d_v01v02  = 0;
    CUdeviceptr d_diag    = 0;
    CUdeviceptr d_res     = 0;
    CUdeviceptr d_b_scale = 0;
    CUdeviceptr d_stop    = 0;
    int         h_stop    = 1;
    T1          h_fixed_rhs_scale = static_cast<T1>(0);
    std::vector<CUdeviceptr> d_rho;

    size_t cell_N              = 0;
    size_t node_N              = 0;
    size_t free_node_N         = 0;
    size_t gss_stride          = 0;
    size_t warm_start_bytes    = 0;
    size_t res_zero_bytes      = 0;
    int    max_jacobi_iter     = 1000;
    int    eff_max_jacobi_iter = 0;
    int    check_interval      = 5;
    int    warn_cnt            = 0;

    std::array<unsigned int, 3> cell_threads_per_block{32, 1, 1};
    std::array<unsigned int, 3> cell_blocks_per_grid{1, 1, 1};
    std::array<unsigned int, 3> node_threads_per_block{32, 1, 1};
    std::array<unsigned int, 3> node_blocks_per_grid{1, 1, 1};

    periodic_edge::arg<T1, CUdeviceptr> d_diag_periodic;
    periodic_edge::arg<T1, CUdeviceptr> d_res_periodic;

    arg() = default;
    arg(const arg&) = delete;
    arg& operator=(const arg&) = delete;

    arg(arg&&) noexcept = default;
    arg& operator=(arg&&) noexcept = default;

    arg(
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
        bool enable = true
    );

    ~arg() noexcept { free_noexcept(); }

    explicit operator bool() const noexcept { return active; }

    void free_noexcept() noexcept {
        if (d_gss)     { (void)cuMemFree(d_gss);     d_gss = 0; }
        if (d_v01v02)  { (void)cuMemFree(d_v01v02);  d_v01v02 = 0; }
        if (d_diag)    { (void)cuMemFree(d_diag);    d_diag = 0; }
        if (d_res)     { (void)cuMemFree(d_res);     d_res = 0; }
        if (d_b_scale) { (void)cuMemFree(d_b_scale); d_b_scale = 0; }
        if (d_stop)    { (void)cuMemFree(d_stop);    d_stop = 0; }

        phi_buffer.clear();
        d_phi.assign(1, 0);
        phi_event.clear();

        cell_E_buffer.clear();
        d_cell_E.clear();
        cell_E_event.clear();

        d_rho.clear();
        jacobi_res_args.clear();
        jacobi_scale_args.clear();
        jacobi_step_args.clear();
        jacobi_check_args.clear();
        E_args.clear();

        d_diag_periodic.free();
        d_res_periodic.free();
        active = false;
    }

    void free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print);
    void calculate_E(unsigned int current_step, CUstream stream_Calc);
};

} // namespace fem::run

#endif // PIC_RUN_FEM_H
