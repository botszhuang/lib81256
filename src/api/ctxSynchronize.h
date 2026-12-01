#ifndef CTX_SYNCHRONIZE_H
#define CTX_SYNCHRONIZE_H

#include "../nv/nv_helper.h"
namespace api {
inline void ctxSynchronize() {
    CHECK_CUDA(cuCtxSynchronize());
}
}
#endif 
