#ifndef PIC_BOUNDARY_FREE_H
#define PIC_BOUNDARY_FREE_H

#include "helper/helper.h"
#include "codegen/boundary/init.h"

namespace pic::boundary::cross_flag {

    template <typename T1>
    inline void free(pic::args<T1> &a) {
        auto &bnd = *a.boundary;
        for (auto &d_ptr : bnd.d_P_is_cross) {
            api::memFree(d_ptr);
            d_ptr = 0;
        }
        bnd.d_P_is_cross.clear();
        bnd.P_is_cross_bytes.clear();
        a.boundary.reset();
    }

} // namespace pic::boundary::cross_flag

namespace pic::boundary::periodic::free {

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        auto &bp = a.boundary->boundary_periodic;
        bp.f0 = ::codegen::boundary::periodic::func(nullptr, false, bp.BP0_name);
        bp.f1 = ::codegen::boundary::periodic::func(nullptr, false, bp.BP1_name);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a) {
        auto &bp = a.boundary->boundary_periodic;
        for (auto &x : bp.args) { x = {}; }
        bp.args.clear();
    }

    template <typename T1>
    inline void execute(pic::args<T1> &a) {
        args(a);
        func(a);
    }

} // namespace pic::boundary::periodic::free

namespace pic::boundary::rebounce::free {

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        auto &bw = a.boundary->boundary_rebounce;
        bw.f0 = ::codegen::boundary::rebounce::func(nullptr, false, bw.BW0_name);
        bw.f1 = ::codegen::boundary::rebounce::func(nullptr, false, bw.BW1_name);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a) {
        auto &bw = a.boundary->boundary_rebounce;
        for (auto &x : bw.args) { x = {}; }
        bw.args.clear();
    }

    template <typename T1>
    inline void execute(pic::args<T1> &a) {
        args(a);
        func(a);
    }

} // namespace pic::boundary::rebounce::free

#endif // PIC_BOUNDARY_FREE_H
