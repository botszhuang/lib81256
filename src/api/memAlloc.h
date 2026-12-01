#ifndef MEM_ALLOC_H
#define MEM_ALLOC_H

#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {
    inline void memAlloc(CUdeviceptr *dptr, size_t bytes) {
        
        CHECK_CUDA(cuMemAlloc(dptr, bytes));
    }

    inline void memFree(CUdeviceptr dptr) {
            CHECK_CUDA(cuMemFree(dptr));
        
    }
}
#endif
