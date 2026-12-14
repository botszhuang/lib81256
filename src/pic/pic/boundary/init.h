#ifndef PIC_BOUNDARY_INIT_H
#define PIC_BOUNDARY_INIT_H

#include "helper/helper.h"
#include "codegen/boundary/init.h"
#include <cstddef>
#include <cstdint>

namespace pic::boundary::cross_flag {

    template <typename T1>
    inline void init(pic::args<T1> &a, size_t num_species = 1) {
        a.boundary.emplace();
        boundary_struct &bnd = *a.boundary;
        bnd.d_P_is_cross.resize(num_species, 0);
        bnd.P_is_cross_bytes.resize(num_species, 0);

        const size_t bytes = a.c0.particle_number * sizeof(uint8_t);
        for (size_t sp = 0; sp < num_species; ++sp) {
            bnd.P_is_cross_bytes[sp] = bytes;
            api::init_and_zero_devptr(bnd.d_P_is_cross[sp], bytes, *a.stream_Calc);
        }
    }

    template <typename T1>
    inline void clear(pic::args<T1> &a, size_t sp = 0) {
        auto &bnd = *a.boundary;
        api::memsetZero(bnd.d_P_is_cross[sp], bnd.P_is_cross_bytes[sp], *a.stream_Calc);
    }

} // namespace pic::boundary::cross_flag

namespace pic::boundary::periodic::init {

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        auto &bp = a.boundary->boundary_periodic;
        bp.f0 = ::codegen::boundary::periodic::func(a.m, true, bp.BP0_name);
        bp.f1 = ::codegen::boundary::periodic::func(a.m, true, bp.BP1_name);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a, size_t sp = 0) {
        boundary_struct &bnd          = *a.boundary;
        boundary_periodic_struct &bp  = bnd.boundary_periodic;
        const unsigned int num_steps  = a.step;
        bp.args.resize(num_steps);

        auto &X                       = a.p->X;
        auto &hash                    = *a.d_periodic_edge_hash;
        CUdeviceptr &d_shift_table    = *a.d_periodic_shift_table;
        CUdeviceptr &d_edge_node_list = *a.d_periodic_node_list;
        CUdeviceptr &d_nodes          = *a.d_nodes;
        CUdeviceptr &d_cross          = bnd.d_P_is_cross[sp];

        for (unsigned int s = 0; s < num_steps; ++s) {
            const unsigned int prev = (s + num_steps - 1) % num_steps;
            bp.args[s].set(
                X[prev].d,
                X[s].d,
                hash.index,
                hash.table,
                d_shift_table,
                d_edge_node_list,
                d_nodes,
                d_cross,
                bp.f0
            );
        }
    }

    template <typename T1>
    inline void setup(pic::args<T1> &a) {
        func(a);
    }

} // namespace pic::boundary::periodic::init

namespace pic::boundary::rebounce::init {

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        auto &bw = a.boundary->boundary_rebounce;
        bw.f0 = ::codegen::boundary::rebounce::func(a.m, true, bw.BW0_name);
        bw.f1 = ::codegen::boundary::rebounce::func(a.m, true, bw.BW1_name);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a, size_t sp = 0) {
        boundary_struct &bnd          = *a.boundary;
        boundary_rebounce_struct &bw  = bnd.boundary_rebounce;
        const unsigned int num_steps  = a.step;
        bw.args.resize(num_steps);

        auto &X                       = a.p->X;
        auto &V                       = a.p->V;
        auto &hash                    = *a.d_triangle_edge_hash;
        CUdeviceptr &d_edge_node_list = *a.d_rebounce_element_node_list;
        CUdeviceptr &d_nodes          = *a.d_nodes;
        CUdeviceptr &d_cross          = bnd.d_P_is_cross[sp];

        for (unsigned int s = 0; s < num_steps; ++s) {
            const unsigned int prev = (s + num_steps - 1) % num_steps;
            bw.args[s].set(
                X[prev].d,
                X[s].d,
                V[prev].d,
                hash.index,
                hash.table,
                d_edge_node_list,
                d_nodes,
                d_cross,
                bw.f0
            );
        }
    }

    template <typename T1>
    inline void setup(pic::args<T1> &a) {
        func(a);
    }

} // namespace pic::boundary::rebounce::init

#endif // PIC_BOUNDARY_INIT_H
