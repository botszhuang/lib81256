#ifndef COPY_TO_DEVICE_H
#define COPY_TO_DEVICE_H

#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {

    inline void copy_to_device(CUdeviceptr dest_d, const auto& src_h, size_t bytes) {
    
        CHECK_CUDA(cuMemcpyHtoD(dest_d, src_h, bytes));
    
    }

    inline void copy_to_device(CUdeviceptr dest_d, const auto& src_h, size_t bytes, CUstream stream_copy) {
    
        CHECK_CUDA(cuMemcpyHtoDAsync(dest_d, src_h, bytes, stream_copy));
    
    }

    inline void copy_d2d(CUdeviceptr dest_d, CUdeviceptr src_d, size_t bytes, CUstream stream) {

        CHECK_CUDA(cuMemcpyDtoDAsync(dest_d, src_d, bytes, stream));
    
    }

} // namespace api
#endif
