#ifndef PIC_RUN_XAV_H
#define PIC_RUN_XAV_H

#include "run_struct.h"
#include "run_helper.h"
#include <cstddef>
#include <utility>
#include <vector>

namespace particle {

template <typename T1>
struct arg {
    bool active = false;

    std::vector<Buffer<T1>> X_buffer;
    std::vector<Buffer<T1>> V_buffer;
    std::vector<Buffer<T1>> A_buffer;

    std::vector<CUdeviceptr> d_X;
    std::vector<CUdeviceptr> d_V;
    std::vector<CUdeviceptr> d_A;

    std::vector<streamEventStruct> X_event;
    std::vector<streamEventStruct> V_event;
    std::vector<streamEventStruct> A_event;

    arg() = default;
    arg(const arg&) = delete;
    arg& operator=(const arg&) = delete;

    arg(arg&& other) noexcept
        : active(std::exchange(other.active, false))
        , X_buffer(std::move(other.X_buffer))
        , V_buffer(std::move(other.V_buffer))
        , A_buffer(std::move(other.A_buffer))
        , d_X(std::move(other.d_X))
        , d_V(std::move(other.d_V))
        , d_A(std::move(other.d_A))
        , X_event(std::move(other.X_event))
        , V_event(std::move(other.V_event))
        , A_event(std::move(other.A_event)) {}

    arg& operator=(arg&& other) noexcept {
        if (this != &other) {
            free_noexcept();
            active   = std::exchange(other.active, false);
            X_buffer = std::move(other.X_buffer);
            V_buffer = std::move(other.V_buffer);
            A_buffer = std::move(other.A_buffer);
            d_X      = std::move(other.d_X);
            d_V      = std::move(other.d_V);
            d_A      = std::move(other.d_A);
            X_event  = std::move(other.X_event);
            V_event  = std::move(other.V_event);
            A_event  = std::move(other.A_event);
        }
        return *this;
    }

    arg(
        const Pic<T1>& g0,
        std::size_t num_steps,
        CUstream stream_Calc,
        CUstream stream_copy,
        CUstream stream_print,
        bool enable = true
    );

    ~arg() noexcept { free_noexcept(); }

    explicit operator bool() const noexcept { return active; }

    void free_noexcept() noexcept {
        X_buffer.clear();
        V_buffer.clear();
        A_buffer.clear();
        d_X.clear();
        d_V.clear();
        d_A.clear();
        X_event.clear();
        V_event.clear();
        A_event.clear();
        active = false;
    }

    void free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print);
};

} // namespace particle

#endif // PIC_RUN_XAV_H
