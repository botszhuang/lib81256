#ifndef API_EVENTS_H
#define API_EVENTS_H

#include <stdexcept>
#include "launchKernel.h"
#include "../nv/nv_helper.h"

namespace api {

// event
inline void eventCreate(CUevent &event, unsigned int flags = CU_EVENT_DEFAULT) {
    CHECK_CUDA(cuEventCreate(&event, flags));
}
inline void eventDestroy(CUevent &event) {
    if (event) {
        CHECK_CUDA(cuEventDestroy(event));
        event = nullptr;
    }
}
inline void eventRecord(CUevent &event, CUstream stream = 0) {
    CHECK_CUDA(cuEventRecord(event, stream));
}
inline void eventSynchronize(CUevent &event) {
    CHECK_CUDA(cuEventSynchronize(event));
}

// stream
inline void streamCreate(CUstream &stream, unsigned int flags = CU_STREAM_DEFAULT) {
    CHECK_CUDA(cuStreamCreate(&stream, flags));
}
inline void streamDestroy(CUstream &stream) {
    if (stream) {
        CHECK_CUDA(cuStreamDestroy(stream));
        stream = nullptr;
    }
}
inline void streamWaitEvent(CUstream &stream, CUevent &event, unsigned int flags = 0) {
    CHECK_CUDA(cuStreamWaitEvent(stream, event, flags));
}
inline void streamSynchronize(CUstream &stream) {
    CHECK_CUDA(cuStreamSynchronize(stream));
}

// host callback (replaces deprecated cuStreamAddCallback)
inline void launchHostFunc(CUstream stream, CUhostFn fn, void* userData) {
    CHECK_CUDA(cuLaunchHostFunc(stream, fn, userData));
}

} // namespace api

#endif // API_EVENTS_H
