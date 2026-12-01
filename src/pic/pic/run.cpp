#include "run.h"
#include <stdexcept>

namespace pic {

template <typename T1>
void run(Pic<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config, std::string ptxCode) {
    (void)config;
    std::error_code dir_ec;
    std::filesystem::create_directories(g0.output_dir, dir_ec);
    if (dir_ec) {
        throw std::runtime_error("Failed to create output directory '" + g0.output_dir + "': " + dir_ec.message());
    }
    ::pic_func::AsyncPrintStatus io_status;
    printf("\n--- GPU:runing the task ---\n");

    
    CUmodule m;
    CUdevice dev;
    CUcontext ctx;
    CUstream stream_Calc;
    CUstream stream_copy;
    CUstream stream_print;

    CHECK_CUDA(cuInit(0));
    CHECK_CUDA(cuDeviceGet(&dev, 0));
    CHECK_CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK_CUDA(cuCtxSetCurrent(ctx));

    Run_NV_JIT_Compiler(m, ptxCode);

    CUdeviceptr d_nodes = 0;
    CUdeviceptr d_triangle_nodes = 0;
    init_const_dev_with_vec(d_nodes,          g0.node);
    init_const_dev_with_vec(d_triangle_nodes, g0.triangle_nodes);

    api::streamCreate(stream_Calc,  CU_STREAM_NON_BLOCKING);
    api::streamCreate(stream_copy,  CU_STREAM_NON_BLOCKING);
    api::streamCreate(stream_print, CU_STREAM_NON_BLOCKING);

    const int max_jacobi_iter = (g0.max_jacobi_iter > 0) ? g0.max_jacobi_iter : 2000;
    const int check_interval  = (g0.jacobi_check_interval > 0) ? g0.jacobi_check_interval : 5;

    // ---------- 1. rho 初始化 ----------
    ::rho::arg<T1> rho_buf(g0, step, stream_Calc, stream_copy, stream_print);

    const auto color_size = g0.periodic_node_color.size();
    std::vector<CUdeviceptr> d_periodic_node_color_indices(color_size, 0);
    for (std::size_t c = 0; c < color_size; ++c) {
        init_const_dev_with_vec(d_periodic_node_color_indices[c], g0.periodic_node_color[c].index_list);
    }

    // ---------- 2. FEM 模組初始化 ----------
    ::fem::run::arg<T1> fem(
        m, g0, d_triangle_nodes, d_nodes, rho_buf.d.data(),
        d_periodic_node_color_indices, step,
        max_jacobi_iter, check_interval,
        stream_Calc, stream_copy, stream_print
    );

    // ---------- 2. 粒子模組初始化 (內部若 particle_number == 0 自動略過) ----------
    ParticleRuntime<T1> prt(
        m, g0, d_triangle_nodes, d_nodes, rho_buf, fem,
        d_periodic_node_color_indices,
        stream_Calc, stream_copy, stream_print
    );

    auto enqueue_field_outputs = [&](unsigned int buf_idx, size_t step_label) {
        queue::copy(rho_buf.h[buf_idx],         stream_copy, rho_buf.event[buf_idx]);
        queue::copy(fem.phi_buffer[buf_idx],    stream_copy, fem.phi_event[buf_idx]);
        queue::copy(fem.cell_E_buffer[buf_idx], stream_copy, fem.cell_E_event[buf_idx]);

        queue::print<T1>(g0, rho_buf.h[buf_idx],         "rho",    step_label, stream_print, rho_buf.event[buf_idx],    io_status, g0.node_number, 1);
        queue::print<T1>(g0, fem.phi_buffer[buf_idx],    "phi",    step_label, stream_print, fem.phi_event[buf_idx],    io_status, g0.node_number, 1);
        queue::print<T1>(g0, fem.cell_E_buffer[buf_idx], "cell_E", step_label, stream_print, fem.cell_E_event[buf_idx], io_status, fem.cell_N, g0.dimension);
    };

    auto particle_outputs = [&](unsigned int buf_idx, size_t step_label) {
        queue::copy(prt.p.X_buffer[buf_idx], stream_copy, prt.p.X_event[buf_idx]);
        queue::copy(prt.p.A_buffer[buf_idx], stream_copy, prt.p.A_event[buf_idx]);
        queue::copy(prt.p.V_buffer[buf_idx], stream_copy, prt.p.V_event[buf_idx]);

        queue::print<T1>(g0, prt.p.X_buffer[buf_idx], "X", step_label, stream_print, prt.p.X_event[buf_idx], io_status);
        queue::print<T1>(g0, prt.p.A_buffer[buf_idx], "A", step_label, stream_print, prt.p.A_event[buf_idx], io_status);
        queue::print<T1>(g0, prt.p.V_buffer[buf_idx], "V", step_label, stream_print, prt.p.V_event[buf_idx], io_status);
    };

    // ---------- 3 & 4. 初始場與主時間迴圈 ----------
    if (prt.active) {
        init_leapfrog<T1>(
            g0,
            prt.p.X_buffer.data(), prt.p.V_buffer.data(), prt.p.A_buffer.data(),
            rho_buf, prt.edge, fem,
            prt.p.X_event[0], prt.p.V_event[0], prt.p.A_event[0],
            stream_Calc, stream_copy, stream_print,
            prt.V0_f, *prt.A_f, io_status
        );

        for (unsigned int l = 1, i = 1; l <= g0.loop_N; ++l) {
            const unsigned int j = (step - 1) - i;

            api::streamWaitEvent(stream_Calc, prt.p.X_event[j].copy, 0);
            queue::calc(prt.X_f, prt.X_args[i].args, g0.blocks, g0.threads, stream_Calc, prt.p.X_event[i]);

            api::streamWaitEvent(stream_Calc, rho_buf.event[i].copy, 0);
            api::memsetZero(rho_buf.h[i].d, rho_buf.h[i].bytes, stream_Calc);

            api::streamWaitEvent(stream_Calc, prt.p.V_event[j].copy, 0);
            prt.edge.apply_boundary(i, stream_Calc);
            prt.edge.deposit_density(i, stream_Calc);
            api::eventRecord(rho_buf.event[i].calc, stream_Calc);

            api::streamWaitEvent(stream_Calc, fem.phi_event[i].copy,    0);
            api::streamWaitEvent(stream_Calc, fem.phi_event[j].copy,    0);
            api::streamWaitEvent(stream_Calc, fem.cell_E_event[i].copy, 0);
            fem.calculate_E(i, stream_Calc);
            api::eventRecord(fem.phi_event[i].calc,    stream_Calc);
            api::eventRecord(fem.cell_E_event[i].calc, stream_Calc);

            api::streamWaitEvent(stream_Calc, prt.p.A_event[i].copy, 0);
            api::memsetZero(prt.p.A_buffer[i].d, prt.p.A_buffer[i].bytes, stream_Calc);
            auto acc_f      = prt.A_f->func();
            auto acc_args_i = prt.A_f->args(i);
            queue::calc(acc_f,   acc_args_i,         prt.A_f->blocks(), prt.A_f->threads(), stream_Calc, prt.p.A_event[i]);
            queue::calc(prt.X_f, prt.V_args[i].args, g0.blocks,         g0.threads,         stream_Calc, prt.p.V_event[i]);

            if (l % g0.print_interval == 0) {
                printf("Loop:% 5i\n", l);

                particle_outputs(i, l);
                enqueue_field_outputs(i, l);
            }
            i = (i + 1) % step;
        }
    } else {
        constexpr unsigned int i = 0;
        api::streamWaitEvent(stream_Calc, rho_buf.event[i].copy,    0);
        api::memsetZero(rho_buf.h[i].d, rho_buf.h[i].bytes, stream_Calc);
        api::eventRecord(rho_buf.event[i].calc, stream_Calc);

        api::streamWaitEvent(stream_Calc, fem.phi_event[i].copy,    0);
        api::streamWaitEvent(stream_Calc, fem.cell_E_event[i].copy, 0);
        fem.calculate_E(i, stream_Calc);
        api::eventRecord(fem.phi_event[i].calc,    stream_Calc);
        api::eventRecord(fem.cell_E_event[i].calc, stream_Calc);

        enqueue_field_outputs(i, 0);
    }

    // ---------- 5. 統一同步與釋放資源 ----------
    std::puts("... Waiting for background prints ...");
    api::streamSynchronize(stream_Calc);
    api::streamSynchronize(stream_copy);
    api::streamSynchronize(stream_print);

    prt.free    (stream_Calc, stream_copy, stream_print);
    for (auto& d_ptr : d_periodic_node_color_indices) { if (d_ptr) { api::memFree(d_ptr); d_ptr = 0; } }
    rho_buf.free(stream_Calc, stream_copy, stream_print);
    fem.free    (stream_Calc, stream_copy, stream_print);

    api::streamDestroy(stream_Calc);
    api::streamDestroy(stream_copy);
    api::streamDestroy(stream_print);

    std::puts("... cuModuleUnload ...");
    CHECK_CUDA(cuModuleUnload(m));

    if (d_triangle_nodes) api::memFree(d_triangle_nodes);
    if (d_nodes) api::memFree(d_nodes);

    CHECK_CUDA(cuDevicePrimaryCtxRelease(dev));
    std::puts("... cuDevicePrimaryCtxRelease ...");

    io_status.rethrow_if_error();
}

template void run<double>(Pic<double>&, spatial_virtual_grid::vGridConfig<double>&, std::string);
template void run<float>(Pic<float>&, spatial_virtual_grid::vGridConfig<float>&, std::string);

} // namespace pic
