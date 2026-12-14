#ifndef PIC_PERIODIC_SUM_DETAIL_H
#define PIC_PERIODIC_SUM_DETAIL_H

#include "helper/helper.h"
#include "codegen/weight/codegen.h"
#include <cstddef>
#include <vector>

namespace pic::periodic_sum::detail {

    inline void init_memory(periodic_edge_struct &pe, size_t num_colors) {

        pe.events.assign(num_colors, nullptr);
        pe.streams.assign(num_colors, nullptr);

        for (auto &e : pe.events)  { api::eventCreate(e); }
        for (auto &s : pe.streams) { api::streamCreate(s, CU_STREAM_NON_BLOCKING); }
    }

    template <typename T1>
    inline void init_func(periodic_edge_struct &pe, CUmodule m, const doggo_pipi<T1> &c0) {
        const size_t num_colors = c0.periodic_node_color.size();
        pe.f.clear();
        pe.f.reserve(num_colors);
        pe.threads = c0.periodic_node_color_threads;
        pe.blocks  = c0.periodic_node_color_blocks;

        for (unsigned int c = 0; c < num_colors; ++c) {
            const auto g_sz = c0.periodic_node_color[c].element_size;
            const bool en   = (g_sz > 0) && (c0.periodic_node_color[c].index_list.size() >= g_sz);
            pe.f.emplace_back(c, m, en);
        }
    }

    inline void init_args(
        periodic_edge_struct &pe,
        CUdeviceptr &d_field,
        std::vector<CUdeviceptr> &d_color_indices
    ) {
        const size_t num_colors = pe.f.size();
        pe.args.resize(num_colors);
        for (size_t c = 0; c < num_colors; ++c) {
            pe.args[c].set(d_field, d_color_indices[c], pe.f[c]);
        }
    }

    inline void launch(periodic_edge_struct &pe, CUstream stream_calc) {

        // fork
        api::streamWaitEvent(stream_calc, *pe.fork);

        const size_t num_colors = pe.events.size();
        
        for (size_t k = 0; k < num_colors; ++k) {
            const size_t c = k;
            auto &e = pe.events[k];
            auto &s = pe.streams[k];
            auto &b = pe.blocks[k];
            auto &t = pe.threads[k];
            api::streamWaitEvent(s, *pe.fork);
            api::launch_kernel(pe.f[c], b, t, 0, s, pe.args[c].args);
            api::eventRecord(e, s);
        }

        // join
        for (auto &e : pe.events) {
            api::streamWaitEvent(stream_calc, e);
        }
    }

    inline void free_memory(periodic_edge_struct &pe) {
        for (auto &e : pe.events)  { api::eventDestroy(e); }
        pe.events.clear();
        pe.fork = nullptr;
        for (auto &s : pe.streams) { api::streamDestroy(s); }
        pe.streams.clear();
    }

    inline void free_func(periodic_edge_struct &pe) {
        pe.f.clear();
        pe.threads.clear();
        pe.blocks.clear();
    }

    inline void free_args(periodic_edge_struct &pe) {
        for (auto &x : pe.args) { x = {}; }
        pe.args.clear();
    }

} // namespace pic::periodic_sum::detail

#endif // PIC_PERIODIC_SUM_DETAIL_H
