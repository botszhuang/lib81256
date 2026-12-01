#include "run_XAV.h"

namespace particle {

template <typename T1>
arg<T1>::arg(
    const Pic<T1>& g0,
    std::size_t num_steps,
    CUstream stream_Calc,
    CUstream stream_copy,
    CUstream stream_print,
    bool enable
) {
    if (!enable || num_steps == 0 || g0.particle_number == 0) {
        return;
    }

    active = true;

    X_buffer.resize(num_steps);
    V_buffer.resize(num_steps);
    A_buffer.resize(num_steps);

    d_X.assign(num_steps, 0);
    d_V.assign(num_steps, 0);
    d_A.assign(num_steps, 0);

    X_event.resize(num_steps);
    V_event.resize(num_steps);
    A_event.resize(num_steps);

    const auto steps_u = static_cast<unsigned int>(num_steps);
    create_Event(X_event.data(), steps_u);
    create_Event(V_event.data(), steps_u);
    create_Event(A_event.data(), steps_u);

    for (std::size_t i = 0; i < num_steps; ++i) {
        init_buffer<T1>(X_buffer[i], g0.X);
        init_buffer<T1>(V_buffer[i], g0.V);
        init_buffer<T1>(A_buffer[i], g0.A);

        d_X[i] = X_buffer[i].d;
        d_V[i] = V_buffer[i].d;
        d_A[i] = A_buffer[i].d;

        api::eventRecord(X_event[i].calc,  stream_Calc);
        api::eventRecord(X_event[i].copy,  stream_copy);
        api::eventRecord(X_event[i].print, stream_print);
        api::eventRecord(V_event[i].calc,  stream_Calc);
        api::eventRecord(V_event[i].copy,  stream_copy);
        api::eventRecord(V_event[i].print, stream_print);
        api::eventRecord(A_event[i].calc,  stream_Calc);
        api::eventRecord(A_event[i].copy,  stream_copy);
        api::eventRecord(A_event[i].print, stream_print);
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

    for (auto& b : X_buffer) { free_buffer(b); }
    for (auto& b : V_buffer) { free_buffer(b); }
    for (auto& b : A_buffer) { free_buffer(b); }

    X_buffer.clear();
    V_buffer.clear();
    A_buffer.clear();
    d_X.clear();
    d_V.clear();
    d_A.clear();

    for (auto& x : X_event) { destroy_Event(x); }
    for (auto& x : V_event) { destroy_Event(x); }
    for (auto& x : A_event) { destroy_Event(x); }

    X_event.clear();
    V_event.clear();
    A_event.clear();

    active = false;
}

template struct arg<float>;
template struct arg<double>;

} // namespace particle
