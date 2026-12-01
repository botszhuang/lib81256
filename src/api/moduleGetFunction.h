#ifndef MODULE_GET_FUNCTION_H
#define MODULE_GET_FUNCTION_H

#include <stdexcept>
#include <string>
#include "../nv/nv_helper.h"

namespace api {
    inline void moduleGetFunction(CUfunction *func, CUmodule m, const char *func_name) {
        CHECK_CUDA_CTX(cuModuleGetFunction(func, m, func_name), func_name);
    }
}
#endif
