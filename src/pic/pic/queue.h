#ifndef PIC_QUEUE_H
#define PIC_QUEUE_H

#include <memory>
#include <string>
#include "pic_args.h"
#include "pic/class/func.h"

namespace pic::queue {

    template <typename T1>
    inline void calc(
        auto &func,
        auto &kernel_args,
        const auto &blocks,
        const auto &threads,
        CUstream stream_Calc,
        buffer<T1> &buf
    ) {
        api::streamWaitEvent(stream_Calc, buf.copy_event, 0);
        api::launch_kernel(func, blocks, threads, 0, stream_Calc, kernel_args);
        api::eventRecord(buf.calc_event, stream_Calc);
    }

    template <typename T1>
    inline void copy(buffer<T1> &buf, CUstream stream_copy) {
        api::streamWaitEvent(stream_copy, buf.calc_event, 0);
        api::streamWaitEvent(stream_copy, buf.print_event, 0);
        api::copy_to_host(buf.h, buf.d, buf.bytes, stream_copy);
        api::eventRecord(buf.copy_event, stream_copy);
    }

    template <typename T1>
    inline void print(
        doggo_pipi<T1> &g0,
        buffer<T1> &buf,
        const std::string &tag,
        size_t index,
        CUstream stream_print,
        ::pic_func::AsyncPrintStatus &io_status,
        size_t count = 0,
        unsigned int dim = 0
    ) {
        io_status.rethrow_if_error();

        api::streamWaitEvent(stream_print, buf.copy_event, 0);
        auto payload = std::make_unique<::pic_func::Payload<T1>>(
            ::pic_func::Payload<T1>{ &g0, buf.h, tag, index, count, dim, &io_status }
        );
        api::launchHostFunc(stream_print, &::pic_func::print_host_func<T1>, payload.get());
        (void)payload.release();
        api::eventRecord(buf.print_event, stream_print);
    }

} // namespace pic::queue

#endif // PIC_QUEUE_H
