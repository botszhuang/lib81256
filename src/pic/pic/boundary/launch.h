#ifndef PIC_BOUNDARY_LAUNCH_H
#define PIC_BOUNDARY_LAUNCH_H

#include "helper/helper.h"
#include <cstddef>

namespace pic::boundary::periodic::launch {

    template <typename T1>
    inline void step0(pic::args<T1> &a, unsigned int i) {
        auto &bp = a.boundary->boundary_periodic;
        api::launch_kernel(
            bp.f0,
            a.c0.periodic_boundary0_blocks,
            a.c0.periodic_boundary0_threads,
            0,
            *a.stream_Calc,
            bp.args[i].args
        );
    }

    template <typename T1>
    inline void step1(pic::args<T1> &a, unsigned int i) {
        auto &bp = a.boundary->boundary_periodic;
        api::launch_kernel(
            bp.f1,
            a.c0.periodic_boundary1_blocks,
            a.c0.periodic_boundary1_threads,
            0,
            *a.stream_Calc,
            bp.args[i].args
        );
    }

} // namespace pic::boundary::periodic::launch

namespace pic::boundary::rebounce::launch {

    template <typename T1>
    inline void step0(pic::args<T1> &a, unsigned int i) {
        auto &bw = a.boundary->boundary_rebounce;
        api::launch_kernel(
            bw.f0,
            a.c0.rebounce_boundary0_blocks,
            a.c0.rebounce_boundary0_threads,
            0,
            *a.stream_Calc,
            bw.args[i].args
        );
    }

    template <typename T1>
    inline void step1(pic::args<T1> &a, unsigned int i) {
        auto &bw = a.boundary->boundary_rebounce;
        api::launch_kernel(
            bw.f1,
            a.c0.rebounce_boundary1_blocks,
            a.c0.rebounce_boundary1_threads,
            0,
            *a.stream_Calc,
            bw.args[i].args
        );
    }

} // namespace pic::boundary::rebounce::launch

#endif // PIC_BOUNDARY_LAUNCH_H
