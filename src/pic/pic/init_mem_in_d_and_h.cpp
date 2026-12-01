#include "run_helper.h"
#include <utility>

template <typename T1>
void init_buffer(Buffer<T1> &buf, const std::vector<T1> &vec) {
    buf.free_noexcept();
    if (vec.empty()) {
        return;
    }
    const size_t bytes = vec.size() * sizeof(T1);
    auto host_mem      = std::make_unique<T1[]>(vec.size());
    CUdeviceptr d_tmp  = 0;
    api::memAlloc(&d_tmp, bytes);

    buf.h     = std::move(host_mem);
    buf.bytes = bytes;
    buf.d     = d_tmp;
}

template void init_buffer<float>(Buffer<float> &buf, const std::vector<float> &vec);
template void init_buffer<double>(Buffer<double> &buf, const std::vector<double> &vec);

template <typename T1>
void free_buffer(Buffer<T1> &buff) {
    const CUdeviceptr d_tmp = std::exchange(buff.d, 0);
    buff.h.reset();
    buff.bytes = 0;
    if (d_tmp) api::memFree(d_tmp);
}

template void free_buffer<float>(Buffer<float> &buff);
template void free_buffer<double>(Buffer<double> &buff);
