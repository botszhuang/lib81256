#include "class.h"
#include <cstdio>
#include <cstddef>
#include <stdexcept>
#include <string>

template <typename T1>
void Pic<T1>::init_rebounce_edge_node_list() {
    printf("running %s ...\n", __FUNCTION__);

    constexpr unsigned int node_number_per_edge = 2;
    const size_t rebounce_edge_count = rebounce_edge_index_list.size();
    if (rebounce_edge_count == 0) {
        rebounce_edge_node_list.clear();
        return;
    }

    if (global_edge.empty() || global_edge.size() % node_number_per_edge != 0) {
        throw std::runtime_error("Input Error: global_edge is empty or its length is not a multiple of 2.");
    }

    const size_t num_global_edges = global_edge.size() / node_number_per_edge;
    rebounce_edge_node_list.resize(rebounce_edge_count * node_number_per_edge);

    for (size_t i = 0; i < rebounce_edge_count; ++i) {
        const size_t raw_edge_id = rebounce_edge_index_list[i];
        if (raw_edge_id >= num_global_edges) {
            throw std::runtime_error("Input Error: rebounce edge ID " + std::to_string(raw_edge_id) + " out of range.");
        }

        const auto e_idx  = raw_edge_id * node_number_per_edge;
        const auto i_node = i * node_number_per_edge;
        rebounce_edge_node_list[i_node]     = global_edge[e_idx];
        rebounce_edge_node_list[i_node + 1] = global_edge[e_idx + 1];
    }
}

template void Pic<double>::init_rebounce_edge_node_list();
template void Pic<float>::init_rebounce_edge_node_list();
