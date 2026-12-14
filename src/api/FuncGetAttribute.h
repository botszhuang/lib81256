#ifndef API_FUNC_GET_ATTRIBUTE_H
#define API_FUNC_GET_ATTRIBUTE_H

#include <stdexcept>
#include "../nv/nv_helper.h"

namespace api::func::attr {

    inline int Get(CUfunction_attribute attrib, CUfunction func) {
        int val = 0;
        CHECK_CUDA(cuFuncGetAttribute(&val, attrib, func));
        return val;
    }

    inline int num_regs(CUfunction func) {
        return Get(CU_FUNC_ATTRIBUTE_NUM_REGS, func);
    }

    inline int static_smem_bytes(CUfunction func) {
        return Get(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func);
    }

    inline int smem_bytes(CUfunction func) {
        return static_smem_bytes(func);
    }

    inline int max_dynamic_smem_bytes(CUfunction func) {
        return Get(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, func);
    }

    inline int local_mem_bytes(CUfunction func) {
        return Get(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func);
    }

    inline int max_threads_per_block(CUfunction func) {
        return Get(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func);
    }

} // namespace api::func::attr

#endif // API_FUNC_GET_ATTRIBUTE_H
