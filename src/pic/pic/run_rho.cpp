#include "run_rho.h"

namespace rho {

template <typename T1>
arg<T1>::arg(
    const Pic<T1>& g0,
    std::size_t num_steps,
    CUstream stream_Calc,
    CUstream stream_copy,
    CUstream stream_print,
    bool enable
) {
    if (!enable || num_steps == 0 || g0.rho.empty()) {
        return;
    }

    active = true;
    h.resize(num_steps);
    d.assign(num_steps, 0);
    event.resize(num_steps);

    create_Event(event.data(), static_cast<unsigned int>(num_steps));

    for (std::size_t i = 0; i < num_steps; ++i) {
        init_buffer<T1>(h[i], g0.rho);
        d[i] = h[i].d;

        api::eventRecord(event[i].calc,  stream_Calc);
        api::eventRecord(event[i].copy,  stream_copy);
        api::eventRecord(event[i].print, stream_print);
    }
}

template <typename T1>
void arg<T1>::free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print) {
    (void)stream_Calc;
    (void)stream_copy;
    (void)stream_print;

    if (!active) {
        return;
    }

    for (auto& b : h) {
        free_buffer(b);
    }
    h.clear();
    d.clear();

    for (auto& e : event) {
        destroy_Event(e);
    }
    event.clear();
    active = false;
}

template struct arg<float>;
template struct arg<double>;

} // namespace rho
