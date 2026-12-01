#include "run_helper.h"

template <typename T>
void init_const_dev_with_vec(CUdeviceptr &d, const std::vector<T>& vec) {
    if (vec.empty()) {
        d = 0;
        return;
    }
    const size_t bytes_index = vec.size() * sizeof(T);
    api::memAlloc(&d, bytes_index);
    api::copy_to_device(d, vec.data(), bytes_index);
}

template void init_const_dev_with_vec<size_t>(CUdeviceptr &, const std::vector<size_t>&);
template void init_const_dev_with_vec<float>(CUdeviceptr &, const std::vector<float>&);
template void init_const_dev_with_vec<double>(CUdeviceptr &, const std::vector<double>&);
