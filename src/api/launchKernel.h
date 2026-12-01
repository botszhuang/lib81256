#ifndef LAUNCH_KERNEL_H
#define LAUNCH_KERNEL_H

#include <cstddef>
#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api {

inline void nvfunc(
    CUfunction f,
    const auto& grid,
    const auto& block,
    unsigned int shared_mem_bytes,
    CUstream stream,
    void** args,
    void** extra
) {
   
    CHECK_CUDA(
        cuLaunchKernel(
            f,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            shared_mem_bytes,
            stream,
            args,
            extra
        )
    );
}

inline void launch_kernel(
    CUfunction kernel_func,
    const auto& grid,
    const auto& block,
    unsigned int shared_mem_bytes,
    CUstream stream,
    void** args
) {
    nvfunc(kernel_func, grid, block, shared_mem_bytes, stream, args, nullptr);
}

} // namespace api
#endif
