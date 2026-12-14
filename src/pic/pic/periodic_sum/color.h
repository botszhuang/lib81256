#ifndef PIC_PERIODIC_SUM_COLOR_H
#define PIC_PERIODIC_SUM_COLOR_H

#include "helper/helper.h"
#include <cstddef>

namespace pic::periodic_sum::color {

    template <typename T1>
    inline void init(pic::args<T1> &a) {
        const auto &c0          = a.c0;
        const size_t num_colors = c0.periodic_node_color.size();
        a.d_color_indices.emplace(num_colors, 0);
        auto &d_colors = *a.d_color_indices;

        for (size_t c = 0; c < num_colors; ++c) {
            const auto &idx_vec = c0.periodic_node_color[c].index_list;
            const size_t bytes  = idx_vec.size() * sizeof(idx_vec[0]);
            api::memAlloc(&d_colors[c], bytes);
            api::copy_to_device(d_colors[c], idx_vec.data(), bytes);
        }
    }

    template <typename T1>
    inline void free(pic::args<T1> &a) {
        for (auto &d_ptr : *a.d_color_indices) {
            api::memFree(d_ptr);
            d_ptr = 0;
        }
        a.d_color_indices->clear();
        a.d_color_indices.reset();
    }

} // namespace pic::periodic_sum::color

#endif // PIC_PERIODIC_SUM_COLOR_H
