#ifndef API_MEM_SET_H
#define API_MEM_SET_H

#include <cstdint>
#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {

    inline void memset(CUdeviceptr dptr, auto value, size_t bytes) {
        CHECK_CUDA(cuMemsetD8(dptr, value, bytes));
    }

    inline void memsetZero(auto dptr, size_t bytes) {
        memset(dptr, 0, bytes);
    }

    inline void memset(CUdeviceptr dptr, auto value, size_t bytes, CUstream stream) {
        CHECK_CUDA(cuMemsetD8Async(dptr, value, bytes, stream));
    }

    inline void memsetD32(CUdeviceptr dptr, std::uint32_t value, size_t count, CUstream stream) {
        CHECK_CUDA(cuMemsetD32Async(dptr, value, count, stream));
    }

    inline void memsetZero(auto dptr, size_t bytes, CUstream stream) {
        memset(dptr, 0, bytes, stream);
    }

} // namespace api
#endif // API_MEM_SET_H
