#ifndef PIC_VARIABLES_RHO_H
#define PIC_VARIABLES_RHO_H

#include "helper/helper.h"

namespace pic::variable::init {

    template <typename T1>
    inline void rho(args<T1> &a) {
        const auto &c0 = a.c0;
        a.rho.emplace();
        init_buffer<T1>(*a.rho, c0.node_number, c0.PRINT_RHO);
        api::memsetZero(a.rho->d, a.rho->bytes, *a.stream_Calc);
        record_buffer_events(*a.rho, a);
    }

} // namespace pic::variable::init

namespace pic::variable::free {

    template <typename T1>
    inline void rho(args<T1> &a) {
        free_buffer(*a.rho);
        a.rho.reset();
    }

} // namespace pic::variable::free

#endif // PIC_VARIABLES_RHO_H
