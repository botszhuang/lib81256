#ifndef PIC_PERIODIC_SUM_DIAG_H
#define PIC_PERIODIC_SUM_DIAG_H

#include "detail.h"

namespace pic::periodic_sum::diag {

    namespace init {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::init_memory(*a.diag_periodic_edge, a.c0.periodic_node_color.size());
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::init_func(*a.diag_periodic_edge, a.m, a.c0);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::init_args(*a.diag_periodic_edge, a.fem->d_diag, *a.d_color_indices);
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.diag_periodic_edge.emplace();
            memory(a);
            func(a);
            a.diag_periodic_edge->fork = &a.fem->diag_done;
        }

    } // namespace init

    template <typename T1>
    inline void launch(pic::args<T1> &a) {
        detail::launch(*a.diag_periodic_edge, *a.stream_Calc);
    }

    namespace free {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            detail::free_memory(*a.diag_periodic_edge);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            detail::free_func(*a.diag_periodic_edge);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            detail::free_args(*a.diag_periodic_edge);
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            memory(a);
            args(a);
            func(a);
            a.diag_periodic_edge.reset();
        }

    } // namespace free

} // namespace pic::periodic_sum::diag

#endif // PIC_PERIODIC_SUM_DIAG_H
