#ifndef PIC_VARIABLES_PERIODIC_H
#define PIC_VARIABLES_PERIODIC_H

#include "helper/helper.h"

namespace pic::variable {

    template <typename T1>
    inline void init_periodic_edges(args<T1> &a) {
        a.d_periodic_edges.emplace(0);
        init_d(*a.d_periodic_edges, a.c0.periodic_edge_index_pairs);
    }

    template <typename T1>
    inline void free_periodic_edges(args<T1> &a) {
        api::memFree(*a.d_periodic_edges);
        a.d_periodic_edges.reset();
    }

    template <typename T1>
    inline void init_periodic_node_list(args<T1> &a) {
        a.d_periodic_node_list.emplace(0);
        init_d(*a.d_periodic_node_list, a.c0.periodic_edge_node_list);
    }

    template <typename T1>
    inline void free_periodic_node_list(args<T1> &a) {
        api::memFree(*a.d_periodic_node_list);
        a.d_periodic_node_list.reset();
    }

    template <typename T1>
    inline void init_periodic_shift_table(args<T1> &a) {
        a.d_periodic_shift_table.emplace(0);
        init_d(*a.d_periodic_shift_table, a.c0.periodic_edge_shift_vectors);
    }

    template <typename T1>
    inline void free_periodic_shift_table(args<T1> &a) {
        api::memFree(*a.d_periodic_shift_table);
        a.d_periodic_shift_table.reset();
    }

    template <typename T1>
    inline void init_periodic_edge_hash(args<T1> &a) {
        a.d_periodic_edge_hash.emplace(a.c0.periodic_edge_hash);
    }

    template <typename T1>
    inline void free_periodic_edge_hash(args<T1> &a) {
        a.d_periodic_edge_hash->free();
        a.d_periodic_edge_hash.reset();
    }

} // namespace pic::variable

#endif // PIC_VARIABLES_PERIODIC_H
