#ifndef PIC_HELPER_H
#define PIC_HELPER_H

#include "pic_args.h"
#include "api/api.h"
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace pic {

    template <typename ElemT>
    inline void init_d_and_h(CUdeviceptr &d, ElemT *&h, size_t &bytes, size_t N, bool pinned = false) {
        bytes = N * sizeof(ElemT);
        if (bytes == 0) {
            d = 0;
            h = nullptr;
            return;
        }
        if (pinned) {
            void *h_raw = nullptr;
            api::memAllocHost(&h_raw, bytes);
            h = static_cast<ElemT *>(h_raw);
        } else {
            h = static_cast<ElemT *>(std::malloc(bytes));
        }
        api::memAlloc(&d, bytes);
    }

    template <typename T1>
    inline void init_d_and_h(CUdeviceptr &d, T1 *&h, size_t &bytes, const std::vector<T1> &vec, bool pinned = false) {
        init_d_and_h<T1>(d, h, bytes, vec.size(), pinned);
        if (!vec.empty()) {
            std::memcpy(h, vec.data(), bytes);
            api::copy_to_device(d, h, bytes);
        }
    }

    template <typename T1>
    inline void init_d(CUdeviceptr &d, const std::vector<T1> &vec) {
        size_t bytes = vec.size() * sizeof(T1);
        if (bytes == 0) {
            d = 0;
            return;
        }
        api::memAlloc(&d, bytes);
        api::copy_to_device(d, vec.data(), bytes);
    }

    template <typename T1>
    inline void init_buffer(buffer<T1> &p, const std::vector<T1> &vec, bool pinned = false) {
        init_d_and_h<T1>(p.d, p.h, p.bytes, vec, pinned);
        p.pinned = (p.bytes > 0) && pinned;

        api::eventCreate(p.copy_event);
        api::eventCreate(p.print_event);
        api::eventCreate(p.calc_event);
    }

    template <typename T1>
    inline void init_buffer(buffer<T1> &p, size_t N, bool pinned = false) {
        init_d_and_h<T1>(p.d, p.h, p.bytes, N, pinned);
        p.pinned = (p.bytes > 0) && pinned;
        if (p.h && p.bytes > 0) {
            std::memset(p.h, 0, p.bytes);
        }

        api::eventCreate(p.copy_event);
        api::eventCreate(p.print_event);
        api::eventCreate(p.calc_event);
    }

    template <typename T1>
    inline void record_buffer_events(buffer<T1> &p, args<T1> &a) {
        api::eventRecord(p.calc_event,  *a.stream_Calc);
        api::eventRecord(p.copy_event,  *a.stream_copy);
        api::eventRecord(p.print_event, *a.stream_print);
    }

    template <typename T1>
    inline void init_buffer_vec(std::vector<buffer<T1>> &vec, const std::vector<T1> &c0_vec, size_t num_buffers, bool pinned = false) {
        vec.resize(num_buffers);
        for (auto &v : vec) { init_buffer<T1>(v, c0_vec, pinned); }
    }

    template <typename T1>
    inline void init_buffer_vec(std::vector<buffer<T1>> &vec, size_t N, size_t num_buffers, bool pinned = false) {
        vec.resize(num_buffers);
        for (auto &v : vec) { init_buffer<T1>(v, N, pinned); }
    }

    template <typename T1>
    inline void free_buffer(buffer<T1> &p) {
        api::eventDestroy(p.copy_event);
        api::eventDestroy(p.print_event);
        api::eventDestroy(p.calc_event);

        api::memFree(p.d);
        p.d = 0;

        if (p.pinned) {
            api::memFreeHost(p.h);
        } else {
            std::free(p.h);
        }
        p.h      = nullptr;
        p.bytes  = 0;
        p.pinned = false;
    }

    template <typename T1>
    inline void free_buffer(buffer<T1> &p, bool /*pinned_hint*/) {
        free_buffer(p);
    }

} // namespace pic

#endif // PIC_HELPER_H
