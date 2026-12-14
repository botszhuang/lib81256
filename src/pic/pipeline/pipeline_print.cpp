#include "run.h"
#include "pic_args.h"

namespace pic {

template <typename T1>
void build_a_print_pipeline(args<T1> &a) {

    const bool has_particles = (a.c0.particle_number > 0);
    const bool has_nodes     = ((a.c0.free_node_number > 0) && (!a.c0.node.empty()));
    const bool has_rho       = (has_particles || has_nodes);

    auto &pipeline = a.print_pipeline;

    // ---------- 定義各個無捕獲 Print Pipeline 步驟 ----------
    auto f_pX = [](args<T1> &a, unsigned int buf_idx, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &prt          = *a.p;
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(prt.X[buf_idx], stream_copy);
        queue::print<T1>(a.c0, prt.X[buf_idx], "X", step_label, stream_print, io_status);
    };

    auto f_pA = [](args<T1> &a, unsigned int buf_idx, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &prt          = *a.p;
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(prt.A[buf_idx], stream_copy);
        queue::print<T1>(a.c0, prt.A[buf_idx], "A", step_label, stream_print, io_status);
    };

    auto f_pV = [](args<T1> &a, unsigned int buf_idx, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &prt          = *a.p;
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(prt.V[buf_idx], stream_copy);
        queue::print<T1>(a.c0, prt.V[buf_idx], "V", step_label, stream_print, io_status);
    };

    auto f_rho = [](args<T1> &a, unsigned int /*buf_idx*/, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(*a.rho, stream_copy);
        queue::print<T1>(a.c0, *a.rho, "rho", step_label, stream_print, io_status, a.c0.node_number, 1);
    };

    auto f_E = [](args<T1> &a, unsigned int buf_idx, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &E            = *a.cell_E;
        auto &cell_N       = *a.cell_N;
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(E[buf_idx], stream_copy);
        queue::print<T1>(a.c0, E[buf_idx], "cell_E", step_label, stream_print, io_status, cell_N, a.c0.dimension);
    };

    auto f_phi = [](args<T1> &a, unsigned int /*buf_idx*/, size_t step_label, ::pic_func::AsyncPrintStatus &io_status) {
        auto &stream_copy  = *a.stream_copy;
        auto &stream_print = *a.stream_print;
        queue::copy(*a.phi, stream_copy);
        queue::print<T1>(a.c0, *a.phi, "phi", step_label, stream_print, io_status, a.c0.node_number, 1);
    };

    // ---------- 組裝 Print Pipeline ----------
    pipeline.clear();

    if (has_particles && a.c0.PRINT_Particle_X) { pipeline.push_back(f_pX);  }
    if (has_particles && a.c0.PRINT_Particle_A) { pipeline.push_back(f_pA);  }
    if (has_particles && a.c0.PRINT_Particle_V) { pipeline.push_back(f_pV);  }
    if (has_rho       && a.c0.PRINT_RHO)        { pipeline.push_back(f_rho); }
    if (has_nodes     && a.c0.PRINT_cell_E)     { pipeline.push_back(f_E);   }
    if (has_nodes     && a.c0.PRINT_PHI)        { pipeline.push_back(f_phi); }
}

template void build_a_print_pipeline<double>(args<double> &);
template void build_a_print_pipeline<float>(args<float> &);

} // namespace pic