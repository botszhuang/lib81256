#ifndef PIC_VARIABLES_REBOUNCE_H
#define PIC_VARIABLES_REBOUNCE_H

#include "helper/helper.h"

namespace pic::variable {

    template <typename T1>
    inline void init_rebounce_element_node_list(args<T1> &a) {
        a.d_rebounce_element_node_list.emplace(0);
        init_d(*a.d_rebounce_element_node_list, a.c0.rebounce_edge_node_list);
    }

    template <typename T1>
    inline void free_rebounce_element_node_list(args<T1> &a) {
        api::memFree(*a.d_rebounce_element_node_list);
        a.d_rebounce_element_node_list.reset();
    }

    template <typename T1>
    inline void init_rebounce_edge_hash(args<T1> &a) {
        a.d_triangle_edge_hash.emplace(a.c0.rebounce_edge_hash);
    }

    template <typename T1>
    inline void free_rebounce_edge_hash(args<T1> &a) {
        a.d_triangle_edge_hash->free();
        a.d_triangle_edge_hash.reset();
    }

} // namespace pic::variable

#endif // PIC_VARIABLES_REBOUNCE_H
