#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include <cstdio>
#include <cstddef>
#include <utility>

namespace pic::geometry {

template <typename T1>
void init_periodic_edge_node_list_and_shift_vectors(doggo_pipi<T1>& sim) {
    std::printf("running %s ...\n", __FUNCTION__);

    const std::size_t count = sim.periodic_edge_index_pairs.size();
    if (count == 0) {
        sim.periodic_edge_node_list.clear();
        sim.periodic_edge_shift_vectors.clear();
        return;
    }

    pic::check::expect(count % 2 == 0, "Input Error: periodic_edge_index_pairs length must be even.");
    pic::check::expect(
        !sim.global_edge.empty() && (sim.global_edge.size() % 2 == 0),
        "Input Error: global_edge is empty or its length is not a multiple of 2."
    );

    const std::size_t num_global_edges = sim.global_edge.size() / 2;
    sim.periodic_edge_node_list.resize(count * 2);
    sim.periodic_edge_shift_vectors.assign(count * sim.dimension, static_cast<T1>(0));

    for (std::size_t i = 0; i < count; i += 2) {
        const auto e0_idx = sim.periodic_edge_index_pairs[i];
        const auto e1_idx = sim.periodic_edge_index_pairs[i + 1];
        pic::check::expect(
            e0_idx < num_global_edges && e1_idx < num_global_edges,
            "Input Error: periodic edge index out of range of global_edge."
        );

        const auto e0_n0 = sim.global_edge[e0_idx * 2];
        const auto e0_n1 = sim.global_edge[e0_idx * 2 + 1];
        const auto e1_n0 = sim.global_edge[e1_idx * 2];
        const auto e1_n1 = sim.global_edge[e1_idx * 2 + 1];

        const auto e0_pos = i * 2;
        sim.periodic_edge_node_list[e0_pos]     = e0_n0;
        sim.periodic_edge_node_list[e0_pos + 1] = e0_n1;

        const auto e1_pos = (i + 1) * 2;
        sim.periodic_edge_node_list[e1_pos]     = e1_n0;
        sim.periodic_edge_node_list[e1_pos + 1] = e1_n1;

        const auto e0_n0_x = sim.node[e0_n0 * 2];
        const auto e0_n0_y = sim.node[e0_n0 * 2 + 1];
        const auto e0_n1_x = sim.node[e0_n1 * 2];
        const auto e0_n1_y = sim.node[e0_n1 * 2 + 1];

        auto e1_n0_x = sim.node[e1_n0 * 2];
        auto e1_n0_y = sim.node[e1_n0 * 2 + 1];
        auto e1_n1_x = sim.node[e1_n1 * 2];
        auto e1_n1_y = sim.node[e1_n1 * 2 + 1];

        const auto e0_vec_x = e0_n1_x - e0_n0_x;
        const auto e0_vec_y = e0_n1_y - e0_n0_y;
        const auto e1_vec_x = e1_n1_x - e1_n0_x;
        const auto e1_vec_y = e1_n1_y - e1_n0_y;

        if ((e0_vec_x * e1_vec_x) + (e0_vec_y * e1_vec_y) < 0) {
            std::swap(e1_n0_x, e1_n1_x);
            std::swap(e1_n0_y, e1_n1_y);
            sim.periodic_edge_node_list[e1_pos]     = e1_n1;
            sim.periodic_edge_node_list[e1_pos + 1] = e1_n0;
        }

        const auto shift_x = e1_n0_x - e0_n0_x;
        const auto shift_y = e1_n0_y - e0_n0_y;

        const auto i_dim = i * sim.dimension;
        sim.periodic_edge_shift_vectors[i_dim]     =  shift_x;
        sim.periodic_edge_shift_vectors[i_dim + 1] =  shift_y;

        const auto i_next_dim = i_dim + sim.dimension;
        sim.periodic_edge_shift_vectors[i_next_dim]     = -shift_x;
        sim.periodic_edge_shift_vectors[i_next_dim + 1] = -shift_y;
    }
}

template void init_periodic_edge_node_list_and_shift_vectors<double>(doggo_pipi<double>&);
template void init_periodic_edge_node_list_and_shift_vectors<float>(doggo_pipi<float>&);

} // namespace pic::geometry
