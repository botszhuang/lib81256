#ifndef PIC_FEM_HELPER_FEM_H
#define PIC_FEM_HELPER_FEM_H

#include "memory.h"
#include "solve_fem_and_E.h"
#include "codegen/fem/fem.h"

namespace pic::fem {

    template <typename T1>
    inline void static_pre_process(pic::args<T1> &a) {
        auto &fem            = *a.fem;
        CUstream stream_calc = *a.stream_Calc;

        api::launch_kernel(fem.LSM_f,    fem.lsm_blocks,    fem.lsm_threads,    0, stream_calc, fem.LSM_args.args);
        api::launch_kernel(fem.diag_f,   fem.diag_blocks,   fem.diag_threads,   0, stream_calc, fem.diag_args.args);
        api::eventRecord(fem.diag_done, stream_calc);
        api::launch_kernel(fem.V01V02_f, fem.v01v02_blocks, fem.v01v02_threads, 0, stream_calc, fem.V01V02_args.args);
    }

    namespace free {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            pic::fem::free::LSM(*a.fem);
            pic::fem::free::V01V02(*a.fem);
            pic::fem::free::diag(*a.fem);
            pic::fem::free::res(*a.fem);
            pic::fem::free::check(*a.fem);
            pic::fem::free::events(*a.fem);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            auto &fem          = *a.fem;
            fem.LSM_f          = ::codegen::fem::local_stiffness_matrix::func(nullptr, false);
            fem.diag_f         = ::codegen::fem::diag::func(nullptr, false);
            fem.V01V02_f       = ::codegen::fem::V01V02::func(nullptr, false);
            fem.jacobi_res_f   = ::codegen::fem::jacobi::residual::func(nullptr, false);
            fem.jacobi_step_f  = ::codegen::fem::jacobi::update_phi::step::func(nullptr, false);
            fem.jacobi_check_f = ::codegen::fem::jacobi::update_phi::check::func(nullptr, false);
            fem.E_f            = ::codegen::fem::E::func(nullptr, false);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            auto &fem             = *a.fem;
            fem.LSM_args          = {};
            fem.diag_args         = {};
            fem.V01V02_args       = {};
            fem.jacobi_res_args   = {};
            fem.jacobi_step_args  = {};
            fem.jacobi_check_args = {};

            for (auto &x : fem.E_args) { x = {}; }
            fem.E_args.clear();
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            memory(a);
            args(a);
            func(a);
            a.fem.reset();
            a.free_node_number.reset();
        }

    } // namespace free

    namespace init {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            const auto &c0       = a.c0;
            const size_t cell_N  = c0.triangle_nodes.size() / 3;
            const size_t node_N  = c0.node_number;
            CUstream stream_calc = *a.stream_Calc;

            alloc::LSM<T1>   (*a.fem, cell_N, stream_calc);
            alloc::V01V02<T1>(*a.fem, cell_N, stream_calc);
            alloc::diag<T1>  (*a.fem, node_N, stream_calc);
            alloc::res<T1>   (*a.fem, node_N, stream_calc);
            alloc::check<T1> (*a.fem, stream_calc);
            alloc::events<T1>(*a.fem);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            fem_struct<T1> &fem = *a.fem;

            fem.LSM_f          = ::codegen::fem::local_stiffness_matrix::func(a.m, true);
            fem.diag_f         = ::codegen::fem::diag::func(a.m, true);
            fem.V01V02_f       = ::codegen::fem::V01V02::func(a.m, true);
            fem.jacobi_res_f   = ::codegen::fem::jacobi::residual::func(a.m, true);
            fem.jacobi_step_f  = ::codegen::fem::jacobi::update_phi::step::func(a.m, true);
            fem.jacobi_check_f = ::codegen::fem::jacobi::update_phi::check::func(a.m, true);
            fem.E_f            = ::codegen::fem::E::func(a.m, true);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            fem_struct<T1> &fem  = *a.fem;
            CUdeviceptr &d_cells = *a.d_triangle_nodes_id;
            CUdeviceptr &d_nodes = *a.d_nodes;

            fem.LSM_args.set   (d_cells, d_nodes, fem.d_LSM);
            fem.diag_args.set  (d_cells, fem.d_LSM, fem.d_diag, fem.diag_f);
            fem.V01V02_args.set(d_cells, d_nodes, fem.d_V01V02, fem.V01V02_f);

            CUdeviceptr &d_phi = a.phi->d;
            CUdeviceptr &d_rho = a.rho->d;

            fem.jacobi_res_args.set  (d_cells, d_phi, fem.d_LSM, fem.d_res, fem.jacobi_res_f);
            fem.jacobi_step_args.set (d_phi, d_rho, fem.d_res, fem.d_diag, fem.jacobi_step_f);
            fem.jacobi_check_args.set(d_phi, d_rho, fem.d_res, fem.d_diag, fem.d_check, fem.jacobi_check_f);

            auto &cell_E = *a.cell_E;
            fem.E_args.resize(a.step);
            for (unsigned int s = 0; s < a.step; ++s) {
                fem.E_args[s].set(d_cells, d_phi, fem.d_V01V02, cell_E[s].d, fem.E_f);
            }
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            const auto &c0     = a.c0;
            a.cell_N           = c0.triangle_nodes.size() / 3;
            a.free_node_number = c0.free_node_number;
            a.fem.emplace();

            memory(a);
            func(a);

            auto &fem                = *a.fem;
            fem.lsm_threads          = c0.threads_per_block_fem_lsm;
            fem.lsm_blocks           = c0.blocks_per_grid_fem_lsm;

            fem.diag_threads         = c0.threads_per_block_fem_diag;
            fem.diag_blocks          = c0.blocks_per_grid_fem_diag;

            fem.v01v02_threads       = c0.threads_per_block_fem_v01v02;
            fem.v01v02_blocks        = c0.blocks_per_grid_fem_v01v02;

            fem.E_threads            = c0.threads_per_block_fem_E;
            fem.E_blocks             = c0.blocks_per_grid_fem_E;

            fem.jacobi_res_threads   = c0.threads_per_block_fem_jacobi_res;
            fem.jacobi_res_blocks    = c0.blocks_per_grid_fem_jacobi_res;

            fem.jacobi_step_threads  = c0.threads_per_block_fem_jacobi_step;
            fem.jacobi_step_blocks   = c0.blocks_per_grid_fem_jacobi_step;

            fem.jacobi_check_threads = c0.threads_per_block_fem_jacobi_check;
            fem.jacobi_check_blocks  = c0.blocks_per_grid_fem_jacobi_check;

            fem.res_zero_bytes       = (!c0.periodic_node_color.empty() ? c0.node_number : c0.free_node_number) * sizeof(T1);
        }

    } // namespace init

} // namespace pic::fem

#endif // PIC_FEM_HELPER_FEM_H
