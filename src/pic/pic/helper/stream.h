#ifndef PIC_HELPER_STREAM_H
#define PIC_HELPER_STREAM_H

#include "helper/helper.h"

namespace pic::stream {

    template <typename T1>
    inline void init(args<T1> &a) {
        a.stream_Calc.emplace(nullptr);
        a.stream_copy.emplace(nullptr);
        a.stream_print.emplace(nullptr);

        api::streamCreate(*a.stream_Calc,  CU_STREAM_NON_BLOCKING);
        api::streamCreate(*a.stream_copy,  CU_STREAM_NON_BLOCKING);
        api::streamCreate(*a.stream_print, CU_STREAM_NON_BLOCKING);
    }

    template <typename T1>
    inline void sync(args<T1> &a) {
        api::streamSynchronize(*a.stream_Calc);
        api::streamSynchronize(*a.stream_copy);
        api::streamSynchronize(*a.stream_print);
    }

    template <typename T1>
    inline void free(args<T1> &a) {
        api::streamDestroy(*a.stream_Calc);
        api::streamDestroy(*a.stream_copy);
        api::streamDestroy(*a.stream_print);

        a.stream_Calc.reset();
        a.stream_copy.reset();
        a.stream_print.reset();
    }

} // namespace pic::stream

#endif // PIC_HELPER_STREAM_H
