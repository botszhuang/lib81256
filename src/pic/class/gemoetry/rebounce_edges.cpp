#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include <cstdio>
#include <cstddef>

namespace pic::geometry {

template <typename T1>
void init_rebounce_edge_node_list(doggo_pipi<T1>& sim) {
    std::printf("running %s ...\n", __FUNCTION__);

    constexpr std::size_t nodes_per_edge = 2;
    const std::size_t rebounce_edge_count = sim.rebounce_edge_index_list.size();
    if (rebounce_edge_count == 0) {
        sim.rebounce_edge_node_list.clear();
        return;
    }

    pic::check::expect(
        !sim.global_edge.empty() && (sim.global_edge.size() % nodes_per_edge == 0),
        "Input Error: global_edge is empty or its length is not a multiple of 2."
    );

    const std::size_t num_global_edges = sim.global_edge.size() / nodes_per_edge;
    sim.rebounce_edge_node_list.resize(rebounce_edge_count * nodes_per_edge);

    for (std::size_t i = 0; i < rebounce_edge_count; ++i) {
        const std::size_t raw_edge_id = sim.rebounce_edge_index_list[i];
        pic::check::expect(raw_edge_id < num_global_edges, "Input Error: rebounce edge ID {} out of range.", raw_edge_id);

        const auto src_offset = raw_edge_id * nodes_per_edge;
        const auto dst_offset = i * nodes_per_edge;
        sim.rebounce_edge_node_list[dst_offset]     = sim.global_edge[src_offset];
        sim.rebounce_edge_node_list[dst_offset + 1] = sim.global_edge[src_offset + 1];
    }
}

template void init_rebounce_edge_node_list<double>(doggo_pipi<double>&);
template void init_rebounce_edge_node_list<float>(doggo_pipi<float>&);

} // namespace pic::geometry
