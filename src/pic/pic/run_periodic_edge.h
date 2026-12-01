#ifndef PIC_PIC_RUN_PERIODIC_EDGE_H
#define PIC_PIC_RUN_PERIODIC_EDGE_H

#include <array>
#include <cstddef>
#include <utility>
#include <vector>
#include "run_struct.h"
#include "codegen/weight/codegen.h"

namespace periodic_edge {

template <
    typename T1,
    typename FieldGetter,
    typename ColorGetter = std::vector<CUdeviceptr>
>
struct arg {
    unsigned int count = 0;
    std::vector<codegen::weight::periodic::func> f;
    std::vector<std::vector<codegen::weight::periodic::arg>> args;

    const std::vector<std::array<unsigned int, 3>>* threads = nullptr;
    const std::vector<std::array<unsigned int, 3>>* blocks  = nullptr;

    arg() = default;
    arg(const arg&) = delete;
    arg& operator=(const arg&) = delete;

    arg(arg&& other) noexcept
        : count(std::exchange(other.count, 0))
        , f(std::move(other.f))
        , args(std::move(other.args))
        , threads(std::exchange(other.threads, nullptr))
        , blocks(std::exchange(other.blocks, nullptr)) {}

    arg& operator=(arg&& other) noexcept {
        if (this != &other) {
            free();
            count   = std::exchange(other.count, 0);
            f       = std::move(other.f);
            args    = std::move(other.args);
            threads = std::exchange(other.threads, nullptr);
            blocks  = std::exchange(other.blocks, nullptr);
        }
        return *this;
    }

    ~arg() noexcept { free(); }

    explicit arg(
        CUmodule& m,
        const Pic<T1>& g0,
        std::size_t num_steps,
        FieldGetter& d_field_in,
        ColorGetter& d_color_in
    );

    void apply(unsigned int i, CUstream stream_Calc);
    void free();

private:
    template <typename TField>
    static CUdeviceptr& select_field(TField& field, std::size_t s);

    template <typename TField, typename TColor>
    void init_common(
        CUmodule& m,
        const Pic<T1>& g0,
        std::size_t num_steps,
        TField& field_buf,
        TColor& color_buf
    );
};

} // namespace periodic_edge

#endif // PIC_PIC_RUN_PERIODIC_EDGE_H
