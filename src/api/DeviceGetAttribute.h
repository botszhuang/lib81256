#ifndef API_DEVICE_GET_ATTRIBUTE_H
#define API_DEVICE_GET_ATTRIBUTE_H

#include <stdexcept>
#include <string>
#include "../nv/nv_helper.h"

namespace api {

    inline CUresult nvInit(unsigned int Flags) {
        return cuInit(Flags);
    }

    inline CUresult DeviceGet(CUdevice *device, int ordinal) {
        return cuDeviceGet(device, ordinal);
    }

    inline CUresult DeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) noexcept {
        return cuDeviceGetAttribute(pi, attrib, dev);
    }

    inline std::string DeviceGetName(CUdevice dev) {
        char name[256]{};
        CHECK_CUDA(cuDeviceGetName(name, sizeof(name), dev));
        return std::string(name);
    }

} // namespace api

namespace api::dev::attr {

    inline int Get(CUdevice_attribute attrib, CUdevice dev) {
        int val = 0;
        CHECK_CUDA(cuDeviceGetAttribute(&val, attrib, dev));
        return val;
    }

    inline int sm_N(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    }

    inline int warp_N(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
    }

    inline int max_threads_per_sm(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev);
    }

    // 單一 SM 最大駐留 Block 數 (例如 RTX 4000 Ada 為 24)
    inline int max_block_per_sm(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev);
    }

    inline int max_regs_per_sm(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, dev);
    }

    inline int max_smem_per_sm(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev);
    }

    inline int cc_major(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    }

    inline int cc_minor(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }

    inline int max_block_x_per_grid(CUdevice dev) {
        return Get(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, dev);
    }

    inline int max_warps_per_sm(CUdevice dev) {
        return max_threads_per_sm(dev) / warp_N(dev);
    }

} // namespace api::dev::attr

#endif // API_DEVICE_GET_ATTRIBUTE_H
