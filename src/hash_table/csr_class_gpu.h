#ifndef HASH_TABLE_CSR_CLASS_GPU_H
#define HASH_TABLE_CSR_CLASS_GPU_H

#include "api/api.h"
#include "csr_class.h"

#include <cstddef>

class csr_hash_class_gpu {
public:
    CUdeviceptr index = 0;
    CUdeviceptr table = 0;

    csr_hash_class_gpu() = default;

    csr_hash_class_gpu(const csr_hash_class_gpu&) = delete;
    csr_hash_class_gpu& operator=(const csr_hash_class_gpu&) = delete;

    csr_hash_class_gpu(csr_hash_class_gpu&& other) noexcept
        : index(other.index), table(other.table) {
        other.index = 0;
        other.table = 0;
    }

    csr_hash_class_gpu& operator=(csr_hash_class_gpu&& other) noexcept {
        if (this != &other) {
            free_noexcept();
            index = other.index;
            table = other.table;
            other.index = 0;
            other.table = 0;
        }
        return *this;
    }

    void free_noexcept() noexcept {
        if (index) { (void)cuMemFree(index); index = 0; }
        if (table) { (void)cuMemFree(table); table = 0; }
    }

    void free() {
        CUdeviceptr idx_tmp = index;
        CUdeviceptr tbl_tmp = table;
        index = 0;
        table = 0;
        if (idx_tmp) api::memFree(idx_tmp);
        if (tbl_tmp) api::memFree(tbl_tmp);
    }

    void copy_to_device(const csr_hash_class & c) {
        auto func1 = [](auto & d, const auto & h_vec) {
            const std::size_t size = h_vec.size() * sizeof(h_vec[0]);
            api::copy_to_device(d, h_vec.data(), size);
        };

        func1(index, c.index);
        func1(table, c.table);
    }

    csr_hash_class_gpu(const csr_hash_class & c) {
        auto func1 = [](auto & d, const auto & h_vec) {
            const std::size_t size = h_vec.size() * sizeof(h_vec[0]);
            api::memAlloc(&d, size);
            api::copy_to_device(d, h_vec.data(), size);
        };

        try {
            func1(index, c.index);
            func1(table, c.table);
        } catch (...) {
            free_noexcept();
            throw;
        }
    }

    ~csr_hash_class_gpu() noexcept { free_noexcept(); }
};

#endif // HASH_TABLE_CSR_CLASS_GPU_H
