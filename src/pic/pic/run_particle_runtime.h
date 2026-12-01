#ifndef PIC_RUN_PARTICLE_RUNTIME_H
#define PIC_RUN_PARTICLE_RUNTIME_H

#include <optional>
#include <utility>
#include "codegen/accelerate/init.h"
#include "codegen/leapfrog/init.h"
#include "run_XAV.h"
#include "run_edge.h"
#include "run_fem.h"
#include "run_rho.h"

namespace pic {

template <typename T1>
struct ParticleRuntime {
    bool        active   = false;
    CUdeviceptr d_charge = 0;
    CUdeviceptr d_mass   = 0;
    CUdeviceptr d_q_m    = 0;

    ::particle::arg<T1> p;
    ::edge::run<T1>     edge;

    codegen::leapfrog::X::V0_func  V0_f{nullptr, false};
    codegen::leapfrog::X::func     X_f{nullptr, false};
    codegen::leapfrog::X::arg      X_args[step]{};
    codegen::leapfrog::X::arg      V_args[step]{};
    std::optional<accelerate::acc> A_f;

    ParticleRuntime() = default;
    ParticleRuntime(const ParticleRuntime&) = delete;
    ParticleRuntime& operator=(const ParticleRuntime&) = delete;

    ParticleRuntime(
        CUmodule& m,
        Pic<T1>& g0,
        CUdeviceptr& d_triangle_nodes,
        CUdeviceptr& d_nodes,
        ::rho::arg<T1>& rho_buf,
        ::fem::run::arg<T1>& fem,
        std::vector<CUdeviceptr>& d_periodic_node_color_indices,
        CUstream stream_Calc,
        CUstream stream_copy,
        CUstream stream_print
    ) {
        if (g0.particle_number == 0) {
            return;
        }

        active = true;

        try {
            init_const_dev_with_vec(d_charge, g0.charge);
            init_const_dev_with_vec(d_mass,   g0.mass);
            init_const_dev_with_vec(d_q_m,    g0.q_m);

            p = ::particle::arg<T1>(g0, step, stream_Calc, stream_copy, stream_print);

            edge.init(
                m, g0, p.d_X.data(), p.d_V.data(), d_charge,
                d_triangle_nodes, d_nodes, rho_buf.d.data(),
                d_periodic_node_color_indices, step,
                stream_Calc, stream_copy, stream_print
            );

            V0_f = codegen::leapfrog::X::V0_func(m, true);
            X_f  = codegen::leapfrog::X::func(m, true);
            codegen::leapfrog::set_multi_XV_buffers(X_args, V_args, p.d_X, p.d_V, p.d_A, step, X_f);

            if (g0.accelerate_type == "const_q_mass") {
                A_f.emplace(accelerate::acc::make_const_q_mass_acc(
                    m, p.d_A, p.d_X, fem.d_cell_E, d_q_m,
                    edge.d_triangle_cell_hash.index,
                    edge.d_triangle_cell_hash.table,
                    d_triangle_nodes, d_nodes,
                    g0.weight_blocks, g0.weight_threads,
                    step
                ));
            } else {
                A_f.emplace(accelerate::acc::make_leapfrog_acc(
                    m, p.d_A, p.d_X, g0.blocks, g0.threads, step
                ));
            }
        } catch (...) {
            free_noexcept();
            throw;
        }
    }

    ~ParticleRuntime() noexcept { free_noexcept(); }

    explicit operator bool() const noexcept { return active; }

    void free_noexcept() noexcept {
        p.free_noexcept();
        edge.free_noexcept();
        A_f.reset();

        if (d_charge) { (void)cuMemFree(d_charge); d_charge = 0; }
        if (d_mass)   { (void)cuMemFree(d_mass);   d_mass   = 0; }
        if (d_q_m)    { (void)cuMemFree(d_q_m);    d_q_m    = 0; }
        active = false;
    }

    void free(CUstream stream_Calc, CUstream stream_copy, CUstream stream_print) {
        if (!active) {
            return;
        }
        p.free   (stream_Calc, stream_copy, stream_print);
        edge.free(stream_Calc, stream_copy, stream_print);
        A_f.reset();

        if (auto p = std::exchange(d_charge, 0)) api::memFree(p);
        if (auto p = std::exchange(d_mass, 0)) api::memFree(p);
        if (auto p = std::exchange(d_q_m, 0)) api::memFree(p);
        active = false;
    }
};

} // namespace pic

#endif // PIC_RUN_PARTICLE_RUNTIME_H
