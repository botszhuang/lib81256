#ifndef PIC_QUEUE_H
#define PIC_QUEUE_H

#include <memory>
#include "run_struct.h"
#include "pic/class/func.h"

namespace pic::queue {

    inline void calc(
        auto &func,
        auto &args,
        const auto& blocks,
        const auto& threads,
        CUstream stream_Calc,
        streamEventStruct &x_event
    ) {
        api::streamWaitEvent(stream_Calc, x_event.copy, 0);
        api::launch_kernel(func, blocks, threads, 0, stream_Calc, args);
        api::eventRecord(x_event.calc, stream_Calc);
    }

    inline void copy(auto &x, CUstream stream_copy, streamEventStruct &x_event) {
        api::streamWaitEvent(stream_copy, x_event.calc, 0);
        api::streamWaitEvent(stream_copy, x_event.print, 0);
        api::copy_to_host(x.h.get(), x.d, x.bytes, stream_copy);
        api::eventRecord(x_event.copy, stream_copy);
    }

    template <typename T1>
    inline void print(
        Pic<T1> &g0,
        Buffer<T1> &buf,
        const std::string &tag,
        size_t index,
        CUstream stream_print,
        streamEventStruct &x_event,
        ::pic_func::AsyncPrintStatus &io_status,
        size_t count = 0,
        unsigned int dim = 0
    ) {
        io_status.rethrow_if_error();

        api::streamWaitEvent(stream_print, x_event.copy, 0);
        auto payload = std::make_unique<::pic_func::Payload<T1>>(
            ::pic_func::Payload<T1>{ &g0, buf.h.get(), tag, index, count, dim, &io_status }
        );
        api::launchHostFunc(stream_print, &::pic_func::print_host_func<T1>, payload.get());
        (void)payload.release();
        api::eventRecord(x_event.print, stream_print);
    }

} // namespace pic::queue
#endif // PIC_QUEUE_H
