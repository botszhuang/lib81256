#ifndef PIC_VARIABLES_COMMON_H
#define PIC_VARIABLES_COMMON_H

#include "helper/helper.h"

namespace pic::variable {

    template <typename T1>
    inline void init_cell_N(args<T1> &a) {
        a.cell_N = a.c0.triangle_nodes.size() / 3;
    }

    template <typename T1>
    inline void free_cell_N(args<T1> &a) {
        a.cell_N.reset();
    }

    template <typename T1>
    inline void init_nodes(args<T1> &a) {
        a.d_nodes.emplace(0);
        init_d(*a.d_nodes, a.c0.node);
    }

    template <typename T1>
    inline void free_nodes(args<T1> &a) {
        api::memFree(*a.d_nodes);
        a.d_nodes.reset();
    }

    template <typename T1>
    inline void init_triangle_nodes_id(args<T1> &a) {
        a.d_triangle_nodes_id.emplace(0);
        init_d(*a.d_triangle_nodes_id, a.c0.triangle_nodes);
    }

    template <typename T1>
    inline void free_triangle_nodes_id(args<T1> &a) {
        api::memFree(*a.d_triangle_nodes_id);
        a.d_triangle_nodes_id.reset();
    }

    template <typename T1>
    inline void init_triangle_cell_hash(args<T1> &a) {
        a.d_triangle_cell_hash.emplace(a.c0.triangle_cell_hash);
    }

    template <typename T1>
    inline void free_triangle_cell_hash(args<T1> &a) {
        a.d_triangle_cell_hash->free();
        a.d_triangle_cell_hash.reset();
    }

} // namespace pic::variable

#endif // PIC_VARIABLES_COMMON_H
