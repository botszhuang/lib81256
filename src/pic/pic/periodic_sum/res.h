#ifndef PIC_PERIODIC_SUM_RES_H
#define PIC_PERIODIC_SUM_RES_H

#include "detail.h"

namespace pic::periodic_sum::res {

    namespace init {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::init_memory(*a.res_periodic_edge, a.c0.periodic_node_color.size());
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::init_func(*a.res_periodic_edge, a.m, a.c0);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::init_args(*a.res_periodic_edge, a.fem->d_res, *a.d_color_indices);
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.res_periodic_edge.emplace();
            memory(a);
            func(a);
            a.res_periodic_edge->fork = &a.fem->jacobi_res_done;
        }

    } // namespace init

    template <typename T1>
    inline void launch(pic::args<T1> &a) {
        detail::launch(*a.res_periodic_edge, *a.stream_Calc);
    }

    namespace free {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::free_memory(*a.res_periodic_edge);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::free_func(*a.res_periodic_edge);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::free_args(*a.res_periodic_edge);
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            memory(a);
            args(a);
            func(a);
            a.res_periodic_edge.reset();
        }

    } // namespace free

} // namespace pic::periodic_sum::res

#endif // PIC_PERIODIC_SUM_RES_H
