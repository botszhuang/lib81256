#ifndef PIC_PERIODIC_SUM_RHO_H
#define PIC_PERIODIC_SUM_RHO_H

#include "detail.h"

namespace pic::periodic_sum::rho {

    namespace init {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::init_memory(*a.rho_periodic_edge, a.c0.periodic_node_color.size());
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::init_func(*a.rho_periodic_edge, a.m, a.c0);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::init_args(*a.rho_periodic_edge, a.rho->d, *a.d_color_indices);
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.rho_periodic_edge.emplace();
            memory(a);
            func(a);
            if (a.c0.has_background_Q0 && a.subtract_Q0.has_value()) {
                a.rho_periodic_edge->fork = &a.subtract_Q0->done;
            } else {
                a.rho_periodic_edge->fork = &a.weight->done;
            }
        }

    } // namespace init

    template <typename T1>
    inline void launch(pic::args<T1> &a) {
        detail::launch(*a.rho_periodic_edge, *a.stream_Calc);
    }

    namespace free {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::free_memory(*a.rho_periodic_edge);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::free_func(*a.rho_periodic_edge);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::free_args(*a.rho_periodic_edge);
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            memory(a);
            args(a);
            func(a);
            a.rho_periodic_edge.reset();
        }

    } // namespace free

} // namespace pic::periodic_sum::rho

#endif // PIC_PERIODIC_SUM_RHO_H
