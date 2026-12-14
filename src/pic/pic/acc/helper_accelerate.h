#ifndef PIC_HELPER_ACCELERATE_H
#define PIC_HELPER_ACCELERATE_H

#include "helper/helper.h"
#include "queue.h"
#include "codegen/accelerate/init.h"

namespace pic::acc {

    template <typename T1>
    inline void launch(pic::args<T1> &a, unsigned int s) {
        auto &acc_fn = *a.A_f;
        auto fn      = acc_fn.func();
        auto k_args  = acc_fn.args(s);
        queue::calc(fn, k_args, acc_fn.blocks(), acc_fn.threads(), *a.stream_Calc, a.p->A[s]);
    }

    namespace free {

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            a.A_f->reset_func();
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            a.A_f->clear_args();
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            args(a);
            func(a);
            a.A_f.reset();
        }

    } // namespace free

    namespace init {

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            const auto &c0 = a.c0;
            if (c0.accelerate_type == "const_q_mass") {
                a.A_f->init_const_q_mass_func(a.m, c0.blocks_per_grid_acc, c0.threads_per_block_acc);
            } else {
                a.A_f->init_leapfrog_func(a.m, c0.blocks_per_grid_acc, c0.threads_per_block_acc);
            }
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            const auto &c0 = a.c0;
            auto &particle = *a.p;
            if (c0.accelerate_type == "const_q_mass") {
                auto &cell_hash = *a.d_triangle_cell_hash;
                a.A_f->set_const_q_mass_args(
                    particle.d_A,
                    particle.d_X,
                    *a.d_cell_E,
                    particle.d_q_m,
                    cell_hash.index,
                    cell_hash.table,
                    *a.d_triangle_nodes_id,
                    *a.d_nodes,
                    a.step
                );
            } else {
                a.A_f->set_leapfrog_args(particle.d_A, particle.d_X, a.step);
            }
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.A_f.emplace();
            func(a);
        }

    } // namespace init

} // namespace pic::acc

#endif // PIC_HELPER_ACCELERATE_H
