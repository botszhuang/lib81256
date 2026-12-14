#ifndef API_H
#define API_H

// keep these headers as simple as possible
// do NOT include complex logic or error checking here

#include "copy_to_host.h"
#include "copy_to_device.h"
#include "ctxSynchronize.h"
#include "launchKernel.h"
#include "events.h"
#include "moduleGetFunction.h"
#include "memAlloc.h"
#include "memSet.h"
#include "meta_data.h"
#include "DeviceGetAttribute.h"
#include "FuncGetAttribute.h"
#include "suggested_thread_and_block_N.h"

namespace api {
    inline void init_and_zero_devptr(auto &dptr, size_t bytes) {
        api::memAlloc(&dptr, bytes);
        api::memsetZero(dptr, bytes);
    }

    inline void init_and_zero_devptr(auto &dptr, size_t bytes, CUstream stream) {
        api::memAlloc(&dptr, bytes);
        api::memsetZero(dptr, bytes, stream);
    }
}

#endif // API_H
