#ifndef PIC_HELPER_LEAPFROG_H
#define PIC_HELPER_LEAPFROG_H

#include "helper/helper.h"
#include "queue.h"
#include "codegen/leapfrog/init.h"
#include <cstddef>

namespace pic::leapfrog {

    namespace launch {

        template <typename T1>
        inline void V0(pic::args<T1> &a, unsigned int s = 0) {
            auto &lf = *a.leapfrog;
            api::launch_kernel(lf.V0_f, a.c0.blocks_per_grid_leapfrog, a.c0.threads_per_block_leapfrog, 0, *a.stream_Calc, lf.V0_args[s].args);
        }

        template <typename T1>
        inline void X(pic::args<T1> &a, unsigned int s) {
            auto &lf = *a.leapfrog;
            queue::calc(lf.X_f, lf.X_args[s].args, a.c0.blocks_per_grid_leapfrog, a.c0.threads_per_block_leapfrog, *a.stream_Calc, a.p->X[s]);
        }

        template <typename T1>
        inline void V(pic::args<T1> &a, unsigned int s) {
            auto &lf = *a.leapfrog;
            queue::calc(lf.V_f, lf.V_args[s].args, a.c0.blocks_per_grid_leapfrog, a.c0.threads_per_block_leapfrog, *a.stream_Calc, a.p->V[s]);
        }

    } // namespace launch

    namespace free {

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            auto &lf = *a.leapfrog;
            lf.V0_f  = ::codegen::leapfrog::X::V0_func(nullptr, false);
            lf.X_f   = ::codegen::leapfrog::X::func(nullptr, false);
            lf.V_f   = ::codegen::leapfrog::X::func(nullptr, false);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            auto &lf = *a.leapfrog;
            for (auto &x : lf.V0_args) { x = {}; }
            for (auto &x : lf.V_args)  { x = {}; }
            for (auto &x : lf.X_args)  { x = {}; }
            lf.V0_args.clear();
            lf.V_args.clear();
            lf.X_args.clear();
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            args(a);
            func(a);
            a.leapfrog.reset();
        }

    } // namespace free

    namespace init {

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            leapfrog_struct &lf = *a.leapfrog;
            lf.V0_f = ::codegen::leapfrog::X::V0_func(a.m, true);
            lf.X_f  = ::codegen::leapfrog::X::func(a.m, true);
            lf.V_f  = lf.X_f;
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            leapfrog_struct &lf    = *a.leapfrog;
            unsigned int num_steps = a.step;

            lf.V0_args.resize(num_steps);
            lf.V_args.resize(num_steps);
            lf.X_args.resize(num_steps);

            auto &X = a.p->X;
            auto &V = a.p->V;
            auto &A = a.p->A;

            lf.V0_args[0].setX(V[0].d, V[num_steps - 1].d, A[0].d, lf.V0_f);

            for (unsigned int i = 0; i < num_steps; ++i) {
                unsigned int j = (i + num_steps - 1) % num_steps;
                lf.X_args[i].setX(X[i].d, X[j].d, V[j].d, lf.X_f);
                lf.V_args[i].setV(V[i].d, V[j].d, A[i].d, lf.V_f);
            }
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.leapfrog.emplace();
            func(a);
        }

    } // namespace init

} // namespace pic::leapfrog

#endif // PIC_HELPER_LEAPFROG_H
