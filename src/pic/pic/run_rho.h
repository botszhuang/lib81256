#ifndef PIC_RUN_RHO_H
#define PIC_RUN_RHO_H

#include "run_struct.h"
#include "run_helper.h"
#include <cstddef>
#include <utility>
#include <vector>

namespace rho {

template <typename T1>
struct arg {
    bool active = false;
    std::vector<Buffer<T1>> h;
    std::vector<CUdeviceptr> d;
    std::vector<streamEventStruct> event;

    arg() = default;
    arg(const arg&) = delete;
    arg& operator=(const arg&) = delete;

    arg(arg&& other) noexcept
        : active(std::exchange(other.active, false))
        , h(std::move(other.h))
        , d(std::move(other.d))
        , event(std::move(other.event)) {}

    arg& operator=(arg&& other) noexcept {
        if (this != &other) {
            free_noexcept();
            active = std::exchange(other.active, false);
            h      = std::move(other.h);
            d      = std::move(other.d);
            event  = std::move(other.event);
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
        h.clear();
        d.clear();
        event.clear();
        active = false;
    }

    void free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print);
};

} // namespace rho

#endif // PIC_RUN_RHO_H
