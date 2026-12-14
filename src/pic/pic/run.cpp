#include "run.h"
#include "pic_args.h"
#include <cmath>
#include <stdexcept>

namespace pic {

template <typename T1>
void run(doggo_pipi<T1> &g0, spatial_virtual_grid::vGridConfig<T1> &config, std::string ptxCode) {

    std::error_code dir_ec;
    std::filesystem::create_directories(g0.output_dir, dir_ec);
    if (dir_ec) {
        throw std::runtime_error("Failed to create output directory '" + g0.output_dir + "': " + dir_ec.message());
    }
    ::pic_func::AsyncPrintStatus io_status;
    printf("\n--- GPU: running the task ---\n");

    args<T1> a(g0, ptxCode, config);

    CHECK_CUDA(cuInit(0));
    CHECK_CUDA(cuDeviceGet(&a.dev, 0));
    CHECK_CUDA(cuDevicePrimaryCtxRetain(&a.ctx, a.dev));
    CHECK_CUDA(cuCtxSetCurrent(a.ctx));

    Run_NV_JIT_Compiler(a.m, ptxCode);
    stream::init(a);

    const bool has_cells     = !a.c0.triangle_nodes.empty();
    const bool has_nodes     = ((a.c0.free_node_number > 0) && (!a.c0.node.empty()));
    const bool has_particles = (a.c0.particle_number > 0);
    const bool has_periodic  = !a.c0.periodic_edge_node_list.empty();
    const bool has_rebounce  = !a.c0.rebounce_edge_node_list.empty();
    const bool has_boundary  = (has_periodic || has_rebounce);
    const bool has_colors    = !a.c0.periodic_node_color.empty();
    const bool has_fixed_bc  = (a.c0.fixed_node_number > 0);
    const bool has_rho       = (has_particles || has_nodes);
    const bool has_phi       = (has_nodes || !a.c0.phi.empty());

    // ---------- 1. 網格、場與粒子資料緩衝區初始化 ----------
    // ---------- 1.1. Constant ----------
    if (has_cells) {
        variable::init_cell_N(a);
        variable::init_triangle_nodes_id(a);
        variable::init_triangle_cell_hash(a);
    }
    if (has_nodes) {  variable::init_nodes(a);  }
    if (has_periodic) {
        variable::init_periodic_edges(a);
        variable::init_periodic_node_list(a);
        variable::init_periodic_shift_table(a);
        variable::init_periodic_edge_hash(a);
    }
    if (has_rebounce) {
        variable::init_rebounce_element_node_list(a);
        variable::init_rebounce_edge_hash(a);
    }

    // ---------- 1.2. Variable ----------
    if (has_rho)       { variable::init::rho(a); }
    if (has_phi)       { variable::init::phi(a); }
    if (has_fixed_bc)  { variable::init::phi_fixed_boundary(a); }
    if (has_nodes)     { variable::init::cell_E_vec(a); }
    if (has_particles) { variable::init::particle_profile(a); }

    // ---------- 2. 各模組 Setup (配置專屬 memory + 載入 kernel func) ----------
    if (has_nodes) { fem::init::setup(a); }
    if (has_particles && a.c0.has_background_Q0) { subtract_Q0::init::setup(a); }
    if (has_colors) {
        periodic_sum::color::init(a);
        if (has_rho)   { periodic_sum::rho::init::setup(a); }
        if (has_nodes) {
            periodic_sum::res::init::setup(a);
            periodic_sum::diag::init::setup(a);
        }
    }
    if (has_particles) {
        leapfrog::init::setup(a);
        weight::init::setup(a);
        acc::init::setup(a);
        if (has_boundary) { boundary::cross_flag::init(a, 1); }
        if (has_periodic) { boundary::periodic::init::setup(a); }
        if (has_rebounce) { boundary::rebounce::init::setup(a); }
    }

    // ---------- 3. 統一綁定 Kernel Args ----------
    if (has_nodes) { fem::init::args(a); }
    if (has_colors) {
        if (has_rho)   { periodic_sum::rho::init::args(a); }
        if (has_nodes) {
            periodic_sum::res::init::args(a);
            periodic_sum::diag::init::args(a);
        }
    }
    if (has_particles) {
        leapfrog::init::args(a);
        weight::init::args(a);
        acc::init::args(a);
        if (has_periodic) { boundary::periodic::init::args(a, 0); }
        if (has_rebounce) { boundary::rebounce::init::args(a, 0); }
    }
    // ---------- 3.5. 靜態預處理 (LSM / diag / V01V02 / 週期對角合併) ----------
    if (has_nodes) {
        fem::static_pre_process(a);
        if (has_colors) {
            periodic_sum::diag::launch(a);
        }
    }

    if (has_particles && a.c0.has_background_Q0) { subtract_Q0::init::args(a); }

    api::streamSynchronize(*a.stream_Calc);

    // ---------- 4. 初始場與主時間迴圈 ----------
    CUstream &stream_Calc = *a.stream_Calc;

    if (has_particles) {
        auto &pipeline = a.pipeline;
        auto &print_F  = a.print_pipeline;

        build_a_print_pipeline(a);

        // --- Step 0 (初始半步 V^{1/2} 與第 0 步輸出) ---
        build_a_pipeline(a, 0);
        for (auto &p : pipeline) { p(a, 0); }
        for (auto &p : print_F)  { p(a, 0, 0, io_status); }

        // --- Step 1 .. loop_N (常規 Leapfrog 主時間迴圈) ---
        build_a_pipeline(a, 1);
        for (unsigned int l = 1, i = 1; l <= a.c0.loop_N; ++l) {
           
            for (auto &simulation : pipeline) { simulation(a, i); }

            if (l % a.c0.print_interval == 0) {
                for (auto &print_data : print_F) {  print_data(a, i, l, io_status);}
                }

            i = (i + 1) % a.step;
        }
    } else if (has_nodes) {
        constexpr unsigned int i = 0;
        build_a_print_pipeline(a);

        api::streamWaitEvent(stream_Calc, a.rho->copy_event, 0);
        api::memsetZero(a.rho->d, a.rho->bytes, stream_Calc);
        api::eventRecord(a.rho->calc_event, stream_Calc);

        api::streamWaitEvent(stream_Calc, a.phi->copy_event,         0);
        api::streamWaitEvent(stream_Calc, (*a.cell_E)[i].copy_event, 0);
        fem::solve_fem_and_E(a, i);
        api::eventRecord(a.phi->calc_event,         stream_Calc);
        api::eventRecord((*a.cell_E)[i].calc_event, stream_Calc);

        for (auto &p : a.print_pipeline) {
            p(a, i, 0, io_status);
        }
    }

    // ---------- 5. 統一同步與釋放資源 ----------
    std::puts("... Waiting for background prints ...");
    stream::sync(a);
    api::ctxSynchronize();

    if (has_particles) {
        acc::free::execute(a);
        if (has_rebounce) { boundary::rebounce::free::execute(a); }
        if (has_periodic) { boundary::periodic::free::execute(a); }
        if (has_boundary) { boundary::cross_flag::free(a); }
        if (a.c0.has_background_Q0) { subtract_Q0::free::execute(a); }
        weight::free::execute(a);
        leapfrog::free::execute(a);
        variable::free::particle_profile(a);
    }

    if (has_colors) {
        if (has_nodes) {
            periodic_sum::diag::free::execute(a);
            periodic_sum::res::free::execute(a);
        }
        if (has_rho) {
            periodic_sum::rho::free::execute(a);
        }
        periodic_sum::color::free(a);
    }

    if (has_nodes) {
        fem::free::execute(a);
        variable::free::cell_E_vec(a);
        variable::free_nodes(a);
    }
    if (has_phi) {
        variable::free::phi(a);
    }
    if (has_rho) {
        variable::free::rho(a);
    }

    if (has_rebounce) {
        variable::free_rebounce_edge_hash(a);
        variable::free_rebounce_element_node_list(a);
    }
    if (has_periodic) {
        variable::free_periodic_edge_hash(a);
        variable::free_periodic_shift_table(a);
        variable::free_periodic_node_list(a);
        variable::free_periodic_edges(a);
    }
    if (has_cells) {
        variable::free_triangle_cell_hash(a);
        variable::free_triangle_nodes_id(a);
        variable::free_cell_N(a);
    }



    stream::free(a);
    (void)cuModuleUnload(a.m);
    a.m = nullptr;
    (void)cuDevicePrimaryCtxRelease(a.dev);
    a.ctx = nullptr;

    io_status.rethrow_if_error();
}

template void run<double>(doggo_pipi<double> &, spatial_virtual_grid::vGridConfig<double> &, std::string);
template void run<float>(doggo_pipi<float> &, spatial_virtual_grid::vGridConfig<float> &, std::string);

} // namespace pic
