#ifndef PIC_WEIGHT_FREE_H
#define PIC_WEIGHT_FREE_H

#include "helper/helper.h"
#include "codegen/weight/codegen.h"

namespace pic::weight::free {

    template <typename T1>
    inline void memory(pic::args<T1> &a) {
        api::eventDestroy(a.weight->done);
    }

    template <typename T1>
    inline void func(pic::args<T1> &a) {
        a.weight->f = ::codegen::weight::func(nullptr, false);
    }

    template <typename T1>
    inline void args(pic::args<T1> &a) {
        for (auto &x : a.weight->args) { x = {}; }
        a.weight->args.clear();
    }

    template <typename T1>
    inline void execute(pic::args<T1> &a) {
        memory(a);
        args(a);
        func(a);
        a.weight.reset();
    }

} // namespace pic::weight::free

#endif // PIC_WEIGHT_FREE_H
