#ifndef PIC_SUBTRACT_Q0_INIT_H
#define PIC_SUBTRACT_Q0_INIT_H

#include "helper/helper.h"
#include "codegen/subtract_Q0/init.h"

namespace pic::subtract_Q0 {

    namespace init {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            auto &sq = *a.subtract_Q0;
            init_d(sq.d_Q0, a.c0.Q_0);
            api::eventCreate(sq.done);
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            a.subtract_Q0->f = ::codegen::subtract_Q0::func(a.m, true);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            auto &sq = *a.subtract_Q0;
            sq.args.resize(a.step);
            for (unsigned int s = 0; s < a.step; ++s) {
                sq.args[s].setQ(a.rho->d, sq.d_Q0, sq.f);
            }
        }

        template <typename T1>
        inline void setup(pic::args<T1> &a) {
            a.subtract_Q0.emplace();
            memory(a);
            func(a);
        }

    } // namespace init

    template <typename T1>
    inline void launch(pic::args<T1> &a, unsigned int s) {
        auto &sq = *a.subtract_Q0;
        api::launch_kernel(
            sq.f,
            a.c0.blocks_per_grid_Q0,
            a.c0.threads_per_block_Q0,
            0,
            *a.stream_Calc,
            sq.args[s].args
        );
        api::eventRecord(sq.done, *a.stream_Calc);
    }

    namespace free {

        template <typename T1>
        inline void memory(pic::args<T1> &a) {
            auto &sq = *a.subtract_Q0;
            api::eventDestroy(sq.done);
            if (sq.d_Q0) {
                api::memFree(sq.d_Q0);
                sq.d_Q0 = 0;
            }
        }

        template <typename T1>
        inline void func(pic::args<T1> &a) {
            a.subtract_Q0->f = ::codegen::subtract_Q0::func(nullptr, false);
        }

        template <typename T1>
        inline void args(pic::args<T1> &a) {
            for (auto &x : a.subtract_Q0->args) { x = {}; }
            a.subtract_Q0->args.clear();
        }

        template <typename T1>
        inline void execute(pic::args<T1> &a) {
            if (!a.subtract_Q0.has_value()) return;
            memory(a);
            args(a);
            func(a);
            a.subtract_Q0.reset();
        }

    } // namespace free

} // namespace pic::subtract_Q0

#endif // PIC_SUBTRACT_Q0_INIT_H
