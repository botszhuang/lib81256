#include "run.h"

namespace pic {

template <typename T1>
void init_leapfrog(
    Pic<T1> &g0,
    Buffer<T1> * X_array,
    Buffer<T1> * V_array,
    Buffer<T1> * A_array,
    rho::arg<T1> & rho_buf,
    edge::run<T1> & edge,
    fem::run::arg<T1> & fem,
    streamEventStruct & X_event,
    streamEventStruct & V_event,
    streamEventStruct & A_event,
    CUstream & stream_calc,
    CUstream & stream_copy,
    CUstream & stream_print,
    codegen::leapfrog::X::func & V0_func,
    accelerate::acc & acc,
    ::pic_func::AsyncPrintStatus & io_status )
{
    api::ctxSynchronize();

    const unsigned int i = 0;
    const unsigned int j = 1;

    // V0_args: V_array[0] (V^{1/2}) = V_array[1] (V^0) + 0.5 * dt * A_array[0] (A^0)
    codegen::leapfrog::X::arg V0_args;
    V0_args.setX(V_array[i].d, V_array[j].d, A_array[i].d, V0_func);

    // 同步初始化 X_array[0] 與 X_array[1] 為 X^0，並將初始速度 V^0 寫入 V_array[1]
    api::copy_to_device(X_array[i].d, g0.X.data(), X_array[i].bytes, stream_copy);
    api::copy_to_device(X_array[j].d, g0.X.data(), X_array[j].bytes, stream_copy);
    api::copy_to_device(V_array[j].d, g0.V.data(), V_array[j].bytes, stream_copy);
    api::copy_to_device(A_array[i].d, g0.A.data(), A_array[i].bytes, stream_copy);
    api::ctxSynchronize();

    api::eventRecord(X_event.calc, stream_calc);
    api::eventRecord(X_event.copy, stream_copy);

    // t = 0: 粒子尚未跨步移動，直接分配初始電荷 rho^0 並計算電位 phi^0 與電場 E^0
    api::streamWaitEvent(stream_calc, rho_buf.event[i].copy, 0);
    api::memsetZero(rho_buf.h[i].d, rho_buf.h[i].bytes, stream_calc);
    edge.deposit_density(i, stream_calc);
    api::eventRecord(rho_buf.event[i].calc, stream_calc);

    api::streamWaitEvent(stream_calc, fem.phi_event[i].copy,    0);
    api::streamWaitEvent(stream_calc, fem.cell_E_event[i].copy, 0);
    fem.calculate_E(i, stream_calc);
    api::eventRecord(fem.phi_event[i].calc,    stream_calc);
    api::eventRecord(fem.cell_E_event[i].calc, stream_calc);

    // 計算初始加速度 A^0 -> A_array[0].d
    unsigned int shared_mem_bytes = 0;
    api::memsetZero(A_array[i].d, A_array[i].bytes, stream_calc);
    auto acc_f      = acc.func();
    auto acc_args_0 = acc.args(i);
    api::launch_kernel(acc_f, acc.blocks(), acc.threads(), shared_mem_bytes, stream_calc, acc_args_0);
    api::eventRecord(A_event.calc, stream_calc);

    // 半步推進 V^{1/2} = V^0 + 0.5 * dt * A^0 -> V_array[0].d
    api::streamWaitEvent(stream_calc, A_event.calc, 0);
    api::launch_kernel(V0_func, g0.blocks, g0.threads, shared_mem_bytes, stream_calc, V0_args.args);
    api::eventRecord(V_event.calc, stream_calc);

    puts("copy X to host ......");
    api::streamWaitEvent(stream_copy, X_event.calc, 0);
    api::copy_to_host(X_array[i].h.get(), X_array[i].d, X_array[i].bytes, stream_copy);
    api::eventRecord(X_event.copy, stream_copy);

    puts("copy A to host ......");
    api::streamWaitEvent(stream_copy, A_event.calc, 0);
    api::copy_to_host(A_array[i].h.get(), A_array[i].d, A_array[i].bytes, stream_copy);
    api::eventRecord(A_event.copy, stream_copy);

    puts("copy V (half-step V^{1/2}) to host ......");
    api::streamWaitEvent(stream_copy, V_event.calc, 0);
    api::copy_to_host(V_array[i].h.get(), V_array[i].d, V_array[i].bytes, stream_copy);
    api::eventRecord(V_event.copy, stream_copy);

    queue::copy(rho_buf.h[i],         stream_copy, rho_buf.event[i]);
    queue::copy(fem.phi_buffer[i],    stream_copy, fem.phi_event[i]);
    queue::copy(fem.cell_E_buffer[i], stream_copy, fem.cell_E_event[i]);

    queue::print<T1>(g0, X_array[i],           "X",      i, stream_print, X_event,             io_status);
    queue::print<T1>(g0, A_array[i],           "A",      i, stream_print, A_event,             io_status);
    queue::print<T1>(g0, V_array[i],           "V",      i, stream_print, V_event,             io_status);
    queue::print<T1>(g0, rho_buf.h[i],         "rho",    i, stream_print, rho_buf.event[i],    io_status, g0.node_number, 1);
    queue::print<T1>(g0, fem.phi_buffer[i],    "phi",    i, stream_print, fem.phi_event[i],    io_status, g0.node_number, 1);
    queue::print<T1>(g0, fem.cell_E_buffer[i], "cell_E", i, stream_print, fem.cell_E_event[i], io_status, fem.cell_N, g0.dimension);
}

template void init_leapfrog<float>(
    Pic<float> &g0,
    Buffer<float> * X_array,
    Buffer<float> * V_array,
    Buffer<float> * A_array,
    rho::arg<float> & rho_buf,
    edge::run<float> & edge,
    fem::run::arg<float> & fem,
    streamEventStruct & X_event,
    streamEventStruct & V_event,
    streamEventStruct & A_event,
    CUstream & stream_calc,
    CUstream & stream_copy,
    CUstream & stream_print,
    codegen::leapfrog::X::func & V0_func,
    accelerate::acc & acc,
    ::pic_func::AsyncPrintStatus & io_status);

template void init_leapfrog<double>(
    Pic<double> &g0,
    Buffer<double> * X_array,
    Buffer<double> * V_array,
    Buffer<double> * A_array,
    rho::arg<double> & rho_buf,
    edge::run<double> & edge,
    fem::run::arg<double> & fem,
    streamEventStruct & X_event,
    streamEventStruct & V_event,
    streamEventStruct & A_event,
    CUstream & stream_calc,
    CUstream & stream_copy,
    CUstream & stream_print,
    codegen::leapfrog::X::func & V0_func,
    accelerate::acc & acc,
    ::pic_func::AsyncPrintStatus & io_status);

} // namespace pic
