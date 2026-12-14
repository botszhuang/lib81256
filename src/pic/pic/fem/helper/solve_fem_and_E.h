#ifndef PIC_FEM_HELPER_SOLVE_FEM_AND_E_H
#define PIC_FEM_HELPER_SOLVE_FEM_AND_E_H

#include "fem/helper/memory.h"
#include "periodic_sum/res.h"
#include <algorithm>
#include <stdexcept>

namespace pic::fem {

    inline void if_not_converged(int h_stop) {
        if (h_stop == 0) {
            throw std::runtime_error("[Warning] Jacobi true residual did not converge.\n");
        }
    }

    template <typename T1>
    inline void solve_fem_and_E(args<T1> &a, unsigned int current_step) {
        const auto &c0        = a.c0;
        auto &fem             = *a.fem;
        CUstream stream_Calc  = *a.stream_Calc;
        const bool has_colors = !c0.periodic_node_color.empty();

        fem.h_check[0] = 0;
        const int interval = c0.jacobi_check_interval;

        for (int iter = 0; iter < c0.max_jacobi_iter; iter += interval) {
            for (int b_idx = 1; b_idx < interval && (iter + b_idx) < c0.max_jacobi_iter; ++b_idx) {
                api::memsetZero(fem.d_res, fem.res_zero_bytes, stream_Calc);
                api::launch_kernel(fem.jacobi_res_f, fem.jacobi_res_blocks, fem.jacobi_res_threads, 0, stream_Calc, fem.jacobi_res_args.args);
                api::eventRecord(fem.jacobi_res_done, stream_Calc);
                if (has_colors) {
                    periodic_sum::res::launch(a);
                }
                api::launch_kernel(fem.jacobi_step_f, fem.jacobi_step_blocks, fem.jacobi_step_threads, 0, stream_Calc, fem.jacobi_step_args.args);
            }

            api::memsetZero(fem.d_res, fem.res_zero_bytes, stream_Calc);
            api::launch_kernel(fem.jacobi_res_f, fem.jacobi_res_blocks, fem.jacobi_res_threads, 0, stream_Calc, fem.jacobi_res_args.args);
            api::eventRecord(fem.jacobi_res_done, stream_Calc);
            if (has_colors) {
                periodic_sum::res::launch(a);
            }

            api::memsetD32(fem.d_check, 1u, 1, stream_Calc);
            api::launch_kernel(fem.jacobi_check_f, fem.jacobi_check_blocks, fem.jacobi_check_threads, 0, stream_Calc, fem.jacobi_check_args.args);

            api::copy_to_host(&fem.h_check[0], fem.d_check, sizeof(int), stream_Calc);
            api::streamSynchronize(stream_Calc);

            if (fem.h_check[0] != 0) {
                break;
            }
        }

        if_not_converged(fem.h_check[0]);
        api::launch_kernel(fem.E_f, fem.E_blocks, fem.E_threads, 0, stream_Calc, fem.E_args[current_step].args);
    }

} // namespace pic::fem

#endif // PIC_FEM_HELPER_SOLVE_FEM_AND_E_H
