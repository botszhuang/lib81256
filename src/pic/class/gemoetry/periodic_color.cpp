#include "pic_gemoetry.h"
#include "class.h"
#include "disjoint_set.h"
#include <algorithm>
#include <cstdio>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::vector<std::pair<std::size_t, std::size_t>> collect_unique_node_pairs(
    const std::vector<std::size_t>& periodic_edge_node_list,
    std::vector<std::size_t>& periodic_node_pairs
) {
    constexpr std::size_t pair_step = 4;
    const std::size_t usable_end = (periodic_edge_node_list.size() / pair_step) * pair_step;

    std::vector<std::pair<std::size_t, std::size_t>> unique_pairs;
    unique_pairs.reserve(usable_end / 2);

    for (std::size_t idx = 0; idx < usable_end; idx += pair_step) {
        std::size_t u0 = periodic_edge_node_list[idx];
        std::size_t v0 = periodic_edge_node_list[idx + 2];
        if (u0 > v0) {
            std::swap(u0, v0);
        }
        unique_pairs.emplace_back(u0, v0);

        std::size_t u1 = periodic_edge_node_list[idx + 1];
        std::size_t v1 = periodic_edge_node_list[idx + 3];
        if (u1 > v1) {
            std::swap(u1, v1);
        }
        unique_pairs.emplace_back(u1, v1);
    }

    std::sort(unique_pairs.begin(), unique_pairs.end());
    unique_pairs.erase(std::unique(unique_pairs.begin(), unique_pairs.end()), unique_pairs.end());

    periodic_node_pairs.resize(unique_pairs.size() * 2);
    #pragma omp parallel for schedule(static) if(unique_pairs.size() >= 16384)
    for (std::size_t k = 0; k < unique_pairs.size(); ++k) {
        periodic_node_pairs[k * 2]     = unique_pairs[k].first;
        periodic_node_pairs[k * 2 + 1] = unique_pairs[k].second;
    }

    return unique_pairs;
}

std::vector<std::vector<std::size_t>> build_periodic_groups(
    const std::vector<std::size_t>& edge_node_list,
    std::vector<std::size_t>& node_pairs,
    std::size_t num_total_nodes
) {
    if (edge_node_list.size() % 4 != 0) {
        std::fprintf(stderr, "Periodic edge node list size must be a multiple of 4.\n");
    }

    const auto unique_pairs = collect_unique_node_pairs(edge_node_list, node_pairs);
    pic_topology::DisjointSet dsu(num_total_nodes);
    std::vector<bool> active(num_total_nodes, false);

    for (const auto& [u, v] : unique_pairs) {
        if (u < num_total_nodes && v < num_total_nodes) {
            active[u] = true;
            active[v] = true;
            dsu.unite(u, v);
        }
    }

    std::unordered_map<std::size_t, std::vector<std::size_t>> root_to_nodes;
    for (std::size_t node_id = 0; node_id < num_total_nodes; ++node_id) {
        if (active[node_id]) {
            root_to_nodes[dsu.find(node_id)].push_back(node_id);
        }
    }

    std::vector<std::vector<std::size_t>> groups;
    groups.reserve(root_to_nodes.size());
    for (auto& [root, nodes] : root_to_nodes) {
        (void)root;
        std::sort(nodes.begin(), nodes.end());
        groups.push_back(std::move(nodes));
    }

    std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
        if (a.size() != b.size()) {
            return a.size() < b.size();
        }
        return a < b;
    });

    return groups;
}

} // namespace

namespace pic::geometry {

template <typename T1>
void init_periodic_node_color(
    doggo_pipi<T1>& sim,
    const std::vector<std::size_t>& edge_node_list,
    std::vector<std::size_t>& node_pairs,
    std::size_t num_total_nodes
) {
    std::printf("running %s ...\n", __FUNCTION__);

    const auto groups = build_periodic_groups(edge_node_list, node_pairs, num_total_nodes);
    sim.periodic_node_color.clear();
    if (groups.empty()) {
        return;
    }

    codegen::weight::periodic::color current_color{
        .element_size = groups[0].size(),
        .index_list   = groups[0]
    };

    for (std::size_t i = 1; i < groups.size(); ++i) {
        const std::size_t sz = groups[i].size();
        if (current_color.element_size != sz) {
            sim.periodic_node_color.push_back(std::move(current_color));
            current_color = codegen::weight::periodic::color{
                .element_size = sz,
                .index_list   = {}
            };
        }
        current_color.index_list.insert(current_color.index_list.end(), groups[i].begin(), groups[i].end());
    }

    sim.periodic_node_color.push_back(std::move(current_color));
}

template void init_periodic_node_color<double>(doggo_pipi<double>&, const std::vector<std::size_t>&, std::vector<std::size_t>&, std::size_t);
template void init_periodic_node_color<float>(doggo_pipi<float>&, const std::vector<std::size_t>&, std::vector<std::size_t>&, std::size_t);

} // namespace pic::geometry
