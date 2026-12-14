#ifndef PIC_FEM_HELPER_MEMORY_H
#define PIC_FEM_HELPER_MEMORY_H

#include "helper/helper.h"
#include "periodic_sum/res.h"
#include "codegen/fem/fem.h"
#include <cstddef>

namespace pic::fem::init::alloc {

    template <typename T1>
    inline void LSM(fem_struct<T1> &fem, size_t cell_N, CUstream stream_calc) {
        auto gss_stride = ::codegen::fem::local_stiffness_matrix::cell_local_matrix_stride(std::size_t(3));
        auto LSM_bytes  = cell_N * sizeof(T1) * gss_stride;
        api::init_and_zero_devptr(fem.d_LSM, LSM_bytes, stream_calc);
    }

    template <typename T1>
    inline void V01V02(fem_struct<T1> &fem, size_t cell_N, CUstream stream_calc) {
        auto V01V02_bytes = cell_N * sizeof(T1) * 4;
        api::init_and_zero_devptr(fem.d_V01V02, V01V02_bytes, stream_calc);
    }

    template <typename T1>
    inline void diag(fem_struct<T1> &fem, size_t node_N, CUstream stream_calc) {
        auto diag_bytes = node_N * sizeof(T1);
        api::init_and_zero_devptr(fem.d_diag, diag_bytes, stream_calc);
    }

    template <typename T1>
    inline void res(fem_struct<T1> &fem, size_t node_N, CUstream stream_calc) {
        auto res_bytes = node_N * sizeof(T1);
        api::init_and_zero_devptr(fem.d_res, res_bytes, stream_calc);
    }

    template <typename T1>
    inline void check(fem_struct<T1> &fem, CUstream stream_calc) {
        fem.check_bytes = sizeof(int);
        api::init_and_zero_devptr(fem.d_check, fem.check_bytes, stream_calc);
        void *h_raw = nullptr;
        api::memAllocHost(&h_raw, fem.check_bytes);
        fem.h_check = static_cast<int *>(h_raw);
        fem.h_check[0] = 0;
    }

    template <typename T1>
    inline void events(fem_struct<T1> &fem) {
        api::eventCreate(fem.diag_done);
        api::eventCreate(fem.jacobi_res_done);
    }

} // namespace pic::fem::init::alloc

namespace pic::fem::free {

    template <typename T1>
    inline void LSM(fem_struct<T1> &fem) {
        api::memFree(fem.d_LSM);
        fem.d_LSM = 0;
    }

    template <typename T1>
    inline void V01V02(fem_struct<T1> &fem) {
        api::memFree(fem.d_V01V02);
        fem.d_V01V02 = 0;
    }

    template <typename T1>
    inline void diag(fem_struct<T1> &fem) {
        api::memFree(fem.d_diag);
        fem.d_diag = 0;
    }

    template <typename T1>
    inline void res(fem_struct<T1> &fem) {
        api::memFree(fem.d_res);
        fem.d_res = 0;
    }

    template <typename T1>
    inline void check(fem_struct<T1> &fem) {
        fem.check_bytes = 0;
        api::memFree(fem.d_check);
        fem.d_check = 0;
        api::memFreeHost(fem.h_check);
        fem.h_check = nullptr;
    }

    template <typename T1>
    inline void events(fem_struct<T1> &fem) {
        api::eventDestroy(fem.diag_done);
        api::eventDestroy(fem.jacobi_res_done);
    }

} // namespace pic::fem::free

#endif // PIC_FEM_HELPER_MEMORY_H
