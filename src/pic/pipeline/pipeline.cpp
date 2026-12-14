#include "run.h"
#include "pic_args.h"

namespace pic {

template <typename T1>
void build_a_pipeline(args<T1> &a, unsigned int idx) {

    const bool is_step0     = (idx == 0);
    const bool has_nodes    = ((a.c0.free_node_number > 0) && (!a.c0.node.empty()));
    const bool has_periodic = !a.c0.periodic_edge_node_list.empty();
    const bool has_rebounce = !a.c0.rebounce_edge_node_list.empty();
    const bool has_boundary = (has_periodic || has_rebounce);
    const bool has_colors   = !a.c0.periodic_node_color.empty();

    auto &pipeline = a.pipeline;

    // ---------- 0. Step 0 專屬：複製初始 X, V, A 至 GPU ----------
    auto f_init_upload = +[](args<T1> &a, unsigned int i) {
        const unsigned int j  = (i + a.step - 1) % a.step;
        auto &c0              = a.c0;
        auto &prt             = *a.p;
        CUstream stream_calc  = *a.stream_Calc;
        CUstream stream_copy  = *a.stream_copy;

        api::ctxSynchronize();
        api::copy_to_device(prt.X[i].d, c0.X.data(), prt.X[i].bytes, stream_copy);
        api::copy_to_device(prt.X[j].d, c0.X.data(), prt.X[j].bytes, stream_copy);
        api::copy_to_device(prt.V[j].d, c0.V.data(), prt.V[j].bytes, stream_copy);
        api::copy_to_device(prt.A[i].d, c0.A.data(), prt.A[i].bytes, stream_copy);
        api::ctxSynchronize();

        api::eventRecord(prt.X[i].calc_event, stream_calc);
        api::eventRecord(prt.X[i].copy_event, stream_copy);
    };

    // ---------- 1. 推進 X (僅 idx > 0 使用) 與清空 rho ----------
    auto f_push_x = +[](args<T1> &a, unsigned int i) {
        leapfrog::launch::X(a, i);
    };

    auto f_zero_rho = +[](args<T1> &a, unsigned int) {
        auto &s   = *a.stream_Calc;
        auto &rho = *a.rho;
        api::streamWaitEvent(s, rho.copy_event, 0);
        api::memsetZero(rho.d, rho.bytes, s);
    };

    // ---------- 2. 邊界條件 (僅 idx > 0 推進 X 後需要) ----------
    auto f_bnd_begin = +[](args<T1> &a, unsigned int i) {
        const unsigned int j = (i + a.step - 1) % a.step;
        auto &s   = *a.stream_Calc;
        auto &prt = *a.p;
        api::streamWaitEvent(s, prt.X[j].copy_event, 0);
        api::streamWaitEvent(s, prt.V[j].copy_event, 0);
        boundary::cross_flag::clear(a, 0);
    };
    auto f_bp0 = +[](args<T1> &a, unsigned int i) { boundary::periodic::launch::step0(a, i); };
    auto f_bw0 = +[](args<T1> &a, unsigned int i) { boundary::rebounce::launch::step0(a, i); };
    auto f_bp1 = +[](args<T1> &a, unsigned int i) { boundary::periodic::launch::step1(a, i); };
    auto f_bw1 = +[](args<T1> &a, unsigned int i) { boundary::rebounce::launch::step1(a, i); };
    auto f_bnd_end = +[](args<T1> &a, unsigned int i) {
        const unsigned int j = (i + a.step - 1) % a.step;
        auto &s   = *a.stream_Calc;
        auto &prt = *a.p;
        api::eventRecord(prt.X[i].calc_event, s);
        api::eventRecord(prt.X[j].calc_event, s);
        api::eventRecord(prt.V[j].calc_event, s);
    };

    // ---------- 3. Weight 與週期邊界節點合併 ----------
    auto f_weight       = +[](args<T1> &a, unsigned int i) { weight::launch(a, i); };
    auto f_periodic_rho = +[](args<T1> &a, unsigned int)   { periodic_sum::rho::launch(a); };
    auto f_rho_event    = +[](args<T1> &a, unsigned int)   { api::eventRecord(a.rho->calc_event, *a.stream_Calc); };

    // ---------- 4. FEM 解電位與電場 ----------
    auto f_fem = +[](args<T1> &a, unsigned int i) {
        auto &s   = *a.stream_Calc;
        auto &phi = *a.phi;
        auto &E   = *a.cell_E;
        api::streamWaitEvent(s, phi.copy_event,  0);
        api::streamWaitEvent(s, E[i].copy_event, 0);
        fem::solve_fem_and_E(a, i);
        api::eventRecord(phi.calc_event,  s);
        api::eventRecord(E[i].calc_event, s);
    };

    // ---------- 5. 加速度 ----------
    auto f_acc = +[](args<T1> &a, unsigned int i) {
        auto &s   = *a.stream_Calc;
        auto &prt = *a.p;
        api::streamWaitEvent(s, prt.A[i].copy_event, 0);
        api::memsetZero(prt.A[i].d, prt.A[i].bytes, s);
        acc::launch(a, i);
    };

    // ---------- 6. 推進 V（區分初始半步 V0 與常規全步 V） ----------
    auto f_v0 = +[](args<T1> &a, unsigned int i) {
        auto &s   = *a.stream_Calc;
        auto &prt = *a.p;
        api::streamWaitEvent(s, prt.V[i].copy_event, 0);
        api::streamWaitEvent(s, prt.A[i].calc_event, 0);
        leapfrog::launch::V0(a, i);
        api::eventRecord(prt.V[i].calc_event, s);
    };

    auto f_v = +[](args<T1> &a, unsigned int i) {
        leapfrog::launch::V(a, i);
    };

    // ---------- 7. Subtract Q0 ----------
    auto f_subtract_Q0 = +[](args<T1> &a, unsigned int i) {
        subtract_Q0::launch(a, i);
    };

    // ---------- 組裝 Pipeline ----------
    pipeline.clear();

    if (is_step0) {
        pipeline.push_back(f_init_upload);
        pipeline.push_back(f_zero_rho);
    } else {

        // ---------- 2. 推進 X ----------
        pipeline.push_back(f_push_x);

        // ---------- 3. 清零 rho ----------
        pipeline.push_back(f_zero_rho);

        // ---------- 4. 邊界處理 ----------
        if (has_boundary) {
            pipeline.push_back(f_bnd_begin);
            if (has_periodic) { pipeline.push_back(f_bp0); }
            if (has_rebounce) { pipeline.push_back(f_bw0); }
            if (has_periodic) { pipeline.push_back(f_bp1); }
            if (has_rebounce) { pipeline.push_back(f_bw1); }
            pipeline.push_back(f_bnd_end);
        }
    }

    // ---------- 5. 電荷權重分配 ----------
    pipeline.push_back(f_weight);
    // ---------- 5.1. Q - Q0 ----------
    if (a.c0.has_background_Q0) { pipeline.push_back(f_subtract_Q0); }
    // ---------- 5.2. periodic edge 合併 ----------
    if (has_colors) { pipeline.push_back(f_periodic_rho); }
    // ---------- 5.3. rho event ----------
    pipeline.push_back(f_rho_event);

    // ---------- 6. FEM ----------
    if (has_nodes)  { pipeline.push_back(f_fem); }

    // ---------- 7. 加速度 ----------
    pipeline.push_back(f_acc);
    
    // ---------- 8. 推進 V ----------
    pipeline.push_back(is_step0 ? f_v0 : f_v);
}

template void build_a_pipeline<double>(args<double> &, unsigned int);
template void build_a_pipeline<float>(args<float> &, unsigned int);

} // namespace pic