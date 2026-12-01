#ifndef RUN_STRUCT_H
#define RUN_STRUCT_H

#include <cstddef>
#include <memory>
#include <utility>
#include "pic/class.h"
#include "api/api.h"

constexpr unsigned int step = 2;

struct streamEventStruct {
    CUevent calc  = nullptr;
    CUevent copy  = nullptr;
    CUevent print = nullptr;

    streamEventStruct() = default;
    streamEventStruct(const streamEventStruct&) = delete;
    streamEventStruct& operator=(const streamEventStruct&) = delete;

    streamEventStruct(streamEventStruct&& other) noexcept
        : calc(std::exchange(other.calc, nullptr))
        , copy(std::exchange(other.copy, nullptr))
        , print(std::exchange(other.print, nullptr)) {}

    streamEventStruct& operator=(streamEventStruct&& other) noexcept {
        if (this != &other) {
            destroy_noexcept();
            calc  = std::exchange(other.calc, nullptr);
            copy  = std::exchange(other.copy, nullptr);
            print = std::exchange(other.print, nullptr);
        }
        return *this;
    }

    void destroy_noexcept() noexcept {
        if (calc)  { (void)cuEventDestroy(calc);  calc  = nullptr; }
        if (copy)  { (void)cuEventDestroy(copy);  copy  = nullptr; }
        if (print) { (void)cuEventDestroy(print); print = nullptr; }
    }

    ~streamEventStruct() noexcept {
        destroy_noexcept();
    }
};

template <typename T1>
struct Buffer {
    std::unique_ptr<T1[]> h;
    size_t                bytes = 0;
    CUdeviceptr           d     = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept
        : h(std::move(other.h))
        , bytes(std::exchange(other.bytes, 0))
        , d(std::exchange(other.d, 0)) {}

    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            free_noexcept();
            h     = std::move(other.h);
            bytes = std::exchange(other.bytes, 0);
            d     = std::exchange(other.d, 0);
        }
        return *this;
    }

    void free_noexcept() noexcept {
        if (d) { (void)cuMemFree(d); d = 0; }
        h.reset();
        bytes = 0;
    }

    ~Buffer() noexcept {
        free_noexcept();
    }
};

#endif // RUN_STRUCT_H
