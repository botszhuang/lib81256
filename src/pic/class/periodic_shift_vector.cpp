#include "class.h"
#include <algorithm>
#include <cstdio>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

template <typename T1>
auto get_edge_2D_nodes_position(const std::vector<T1>& node, const std::vector<size_t>& global_edge, size_t edge_idx) {
    auto n0 = global_edge[edge_idx * 2];
    auto n1 = global_edge[edge_idx * 2 + 1];
    return std::make_tuple(node[n0 * 2], node[n0 * 2 + 1], node[n1 * 2], node[n1 * 2 + 1]);
}

template <typename T1>
void Pic<T1>::init_periodic_edge_node_list_and_shift_vectors() {
    printf("running %s ...\n", __FUNCTION__);

    const size_t count = periodic_edge_index_pairs.size();
    if (count == 0) {
        periodic_edge_node_list.clear();
        periodic_edge_shift_vectors.clear();
        return;
    }

    if (count % 2 != 0) {
        throw std::runtime_error("Input Error: periodic_edge_index_pairs length must be even.");
    }
    if (global_edge.empty() || global_edge.size() % 2 != 0) {
        throw std::runtime_error("Input Error: global_edge is empty or its length is not a multiple of 2.");
    }

    const size_t num_global_edges = global_edge.size() / 2;

    periodic_edge_node_list.resize(count * 2);
    periodic_edge_shift_vectors.assign(count * dimension, static_cast<T1>(0));

    for (size_t i = 0; i < count; i += 2) {
        const auto e0_idx = periodic_edge_index_pairs[i];
        const auto e1_idx = periodic_edge_index_pairs[i + 1];

        if (e0_idx >= num_global_edges || e1_idx >= num_global_edges) {
            throw std::runtime_error("Input Error: periodic edge index out of range of global_edge.");
        }

        const auto e0_n0 = global_edge[e0_idx * 2];
        const auto e0_n1 = global_edge[e0_idx * 2 + 1];
        const auto e1_n0 = global_edge[e1_idx * 2];
        const auto e1_n1 = global_edge[e1_idx * 2 + 1];

        const auto ii_plus = i * 2;
        periodic_edge_node_list[ii_plus]         = e0_n0;
        periodic_edge_node_list[ii_plus + 1]     = e0_n1;

        const auto ii_plus_next = (i + 1) * 2;
        periodic_edge_node_list[ii_plus_next]     = e1_n0;
        periodic_edge_node_list[ii_plus_next + 1] = e1_n1;

        auto e0_n0_x = node[e0_n0 * 2];
        auto e0_n0_y = node[e0_n0 * 2 + 1];
        auto e0_n1_x = node[e0_n1 * 2];
        auto e0_n1_y = node[e0_n1 * 2 + 1];
        auto e1_n0_x = node[e1_n0 * 2];
        auto e1_n0_y = node[e1_n0 * 2 + 1];
        auto e1_n1_x = node[e1_n1 * 2];
        auto e1_n1_y = node[e1_n1 * 2 + 1];

        auto e0_vec_x = e0_n1_x - e0_n0_x;
        auto e0_vec_y = e0_n1_y - e0_n0_y;
        auto e1_vec_x = e1_n1_x - e1_n0_x;
        auto e1_vec_y = e1_n1_y - e1_n0_y;

        auto dot_product = (e0_vec_x * e1_vec_x) + (e0_vec_y * e1_vec_y);
        if (dot_product < 0) {
            std::swap(e1_n0_x, e1_n1_x);
            std::swap(e1_n0_y, e1_n1_y);

            periodic_edge_node_list[ii_plus_next]     = e1_n1;
            periodic_edge_node_list[ii_plus_next + 1] = e1_n0;
        }

        auto shift_x = e1_n0_x - e0_n0_x;
        auto shift_y = e1_n0_y - e0_n0_y;

        const auto i_dim = i * dimension;
        periodic_edge_shift_vectors[i_dim]      =  shift_x;
        periodic_edge_shift_vectors[i_dim + 1]  =  shift_y;

        const auto i_2dim = i_dim + dimension;
        periodic_edge_shift_vectors[i_2dim]     = -shift_x;
        periodic_edge_shift_vectors[i_2dim + 1] = -shift_y;
    }
}

template void Pic<double>::init_periodic_edge_node_list_and_shift_vectors();
template void Pic<float>::init_periodic_edge_node_list_and_shift_vectors();
