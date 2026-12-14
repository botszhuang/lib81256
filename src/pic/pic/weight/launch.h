#ifndef PIC_WEIGHT_LAUNCH_H
#define PIC_WEIGHT_LAUNCH_H

#include "helper/helper.h"

namespace pic::weight {

    template <typename T1>
    inline void launch(pic::args<T1> &a, unsigned int s) {
        api::launch_kernel(
            a.weight->f,
            a.c0.weight_blocks,
            a.c0.weight_threads,
            0,
            *a.stream_Calc,
            a.weight->args[s].args
        );
        api::eventRecord(a.weight->done, *a.stream_Calc);
    }

} // namespace pic::weight

#endif // PIC_WEIGHT_LAUNCH_H
