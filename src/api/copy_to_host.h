#ifndef COPY_TO_HOST_H
#define COPY_TO_HOST_H

#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {

    inline void copy_to_host(const auto& dest_h, CUdeviceptr src_d, size_t bytes) {

        CHECK_CUDA(cuMemcpyDtoH(dest_h, src_d, bytes));
        
    }

    inline void copy_to_host(const auto& dest_h, CUdeviceptr src_d, size_t bytes, CUstream stream_copy) {

        CHECK_CUDA(cuMemcpyDtoHAsync(dest_h, src_d, bytes, stream_copy));

    }

} // namespace api
#endif
