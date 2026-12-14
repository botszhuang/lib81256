#ifndef PIC_VARIABLES_PHI_H
#define PIC_VARIABLES_PHI_H

#include "helper/helper.h"

namespace pic::variable::init {

    template <typename T1>
    inline void phi(args<T1> &a) {
        const auto &c0 = a.c0;
        a.phi.emplace();
        init_buffer<T1>(*a.phi, c0.node_number, c0.PRINT_PHI);
        api::memsetZero(a.phi->d, a.phi->bytes, *a.stream_Calc);
        record_buffer_events(*a.phi, a);
    }

    template <typename T1>
    inline void phi_fixed_boundary(args<T1> &a) {
        const auto &c0          = a.c0;
        CUstream stream_calc    = *a.stream_Calc;
        size_t offset_bytes     = c0.free_node_number * sizeof(T1);
        size_t copy_bytes       = c0.fixed_node_number * sizeof(T1);
        CUdeviceptr d_phi_fixed = a.phi->d + static_cast<CUdeviceptr>(offset_bytes);

        api::copy_to_device(d_phi_fixed, c0.phi.data(), copy_bytes, stream_calc);
    }

} // namespace pic::variable::init

namespace pic::variable::free {

    template <typename T1>
    inline void phi(args<T1> &a) {
        free_buffer(*a.phi);
        a.phi.reset();
    }

} // namespace pic::variable::free

#endif // PIC_VARIABLES_PHI_H
