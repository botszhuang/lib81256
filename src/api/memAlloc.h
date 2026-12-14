#ifndef MEM_ALLOC_H
#define MEM_ALLOC_H

#include <cstddef>
#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {
    inline void memAlloc(CUdeviceptr *dptr, size_t bytes) {
        CHECK_CUDA(cuMemAlloc(dptr, bytes));
    }

    inline void memFree(CUdeviceptr dptr) {
        if (dptr) {
            CHECK_CUDA(cuMemFree(dptr));
        }
    }

    inline void memAllocHost(void **ptr, size_t bytes) {
        CHECK_CUDA(cuMemAllocHost(ptr, bytes));
    }

    inline void memFreeHost(void *ptr) {
        if (ptr) {
            CHECK_CUDA(cuMemFreeHost(ptr));
        }
    }
} // namespace api

#endif
