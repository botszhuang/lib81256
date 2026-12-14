#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include "disjoint_set.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

template <typename ScalarT>
std::unordered_map<std::size_t, ScalarT> collect_fixed_node_phi_map(
    const std::vector<std::size_t>& fixed_nodes,
    const std::vector<ScalarT>& fixed_phi,
    std::size_t node_count
) {
    std::unordered_map<std::size_t, ScalarT> phi_map;
    phi_map.reserve(fixed_nodes.size());

    for (std::size_t k = 0; k < fixed_nodes.size(); ++k) {
        const std::size_t node_id = fixed_nodes[k];
        pic::check::expect(node_id < node_count, "Boundary Setup Error: fixed node index {} out of range.", node_id);
        const ScalarT val = fixed_phi[k];
        auto [it, inserted] = phi_map.emplace(node_id, val);
        if (!inserted) {
            const ScalarT tol = static_cast<ScalarT>(1e-6) * (static_cast<ScalarT>(1) + std::abs(it->second));
            pic::check::expect(
                std::abs(val - it->second) <= tol,
                "Boundary Setup Error: conflicting phi values for duplicate fixed node #{}.",
                node_id
            );
        }
    }
    return phi_map;
}

template <typename ScalarT>
void propagate_periodic_fixed_phi(
    std::unordered_map<std::size_t, ScalarT>& phi_map,
    std::size_t node_count,
    std::uint32_t dim,
    const std::vector<ScalarT>& coords,
    const std::vector<std::size_t>& edges,
    const std::vector<std::size_t>& periodic_pairs
) {
    if (periodic_pairs.empty()) {
        return;
    }
    pic::check::expect(
        periodic_pairs.size() % 2 == 0,
        "Boundary Setup Error: periodic_edge_index_pairs length must be even."
    );

    pic_topology::DisjointSet dsu(node_count);
    for (std::size_t i = 0; i + 1 < periodic_pairs.size(); i += 2) {
        const auto e0_idx = periodic_pairs[i];
        const auto e1_idx = periodic_pairs[i + 1];
        pic::check::expect(
            e0_idx * 2 + 1 < edges.size() && e1_idx * 2 + 1 < edges.size(),
            "Boundary Setup Error: periodic edge index out of range of global_edge."
        );

        const auto e0_n0 = edges[e0_idx * 2];
        const auto e0_n1 = edges[e0_idx * 2 + 1];
        auto e1_n0 = edges[e1_idx * 2];
        auto e1_n1 = edges[e1_idx * 2 + 1];

        const auto e0_vx = coords[e0_n1 * dim]     - coords[e0_n0 * dim];
        const auto e0_vy = coords[e0_n1 * dim + 1] - coords[e0_n0 * dim + 1];
        const auto e1_vx = coords[e1_n1 * dim]     - coords[e1_n0 * dim];
        const auto e1_vy = coords[e1_n1 * dim + 1] - coords[e1_n0 * dim + 1];

        if ((e0_vx * e1_vx + e0_vy * e1_vy) < static_cast<ScalarT>(0)) {
            std::swap(e1_n0, e1_n1);
        }

        if (e0_n0 < node_count && e1_n0 < node_count) {
            dsu.unite(e0_n0, e1_n0);
        }
        if (e0_n1 < node_count && e1_n1 < node_count) {
            dsu.unite(e0_n1, e1_n1);
        }
    }

    std::unordered_map<std::size_t, std::pair<std::size_t, ScalarT>> root_to_fixed;
    for (const auto& [id, val] : phi_map) {
        const auto root = dsu.find(id);
        auto [it, inserted] = root_to_fixed.emplace(root, std::make_pair(id, val));
        if (!inserted) {
            const ScalarT ref_phi = it->second.second;
            const ScalarT tol = static_cast<ScalarT>(1e-6) * (static_cast<ScalarT>(1) + std::abs(ref_phi));
            pic::check::expect(
                std::abs(val - ref_phi) <= tol,
                "Boundary Setup Error: conflicting phi on periodic partner nodes #{} and #{}.",
                it->second.first, id
            );
        }
    }

    std::size_t auto_added = 0;
    for (std::size_t id = 0; id < node_count; ++id) {
        if (phi_map.find(id) == phi_map.end()) {
            auto it = root_to_fixed.find(dsu.find(id));
            if (it != root_to_fixed.end()) {
                phi_map.emplace(id, it->second.second);
                ++auto_added;
            }
        }
    }
    if (auto_added > 0) {
        std::printf(
            "[Info] Auto-added %zu periodic partner node(s) to fixed_boudary_node_list to preserve periodicity.\n",
            auto_added
        );
    }
}

template <typename VecT>
void swap_node_indices(std::size_t old_id, std::size_t new_id, VecT& indices) {
    #pragma omp parallel for schedule(static) if(indices.size() >= 16384)
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] == old_id) {
            indices[i] = new_id;
        } else if (indices[i] == new_id) {
            indices[i] = old_id;
        }
    }
}

} // namespace

namespace pic::geometry {

template <typename T1>
void move_fixed_nodes_to_end(doggo_pipi<T1>& sim) {
    sim.free_node_number  = sim.node_number;
    sim.fixed_node_number = 0;

    if (sim.node_number == 0 || sim.dimension == 0) {
        return;
    }

    if (sim.fixed_boudary_node_list.empty()) {
        pic::check::expect(
            sim.phi.empty(),
            "Boundary Setup Error: sim.phi must be empty when fixed_boudary_node_list is empty."
        );
        return;
    }

    if (sim.phi.empty()) {
        sim.phi.assign(sim.fixed_boudary_node_list.size(), static_cast<T1>(0));
    } else {
        pic::check::expect(
            sim.phi.size() == sim.fixed_boudary_node_list.size(),
            "Boundary Setup Error: sim.phi.size() must match fixed_boudary_node_list.size()."
        );
    }

    const std::size_t flat_size = sim.node_number * static_cast<std::size_t>(sim.dimension);
    pic::check::expect(
        sim.node.size() >= flat_size,
        "Boundary Setup Error: sim.node.size() is smaller than node_number * dimension."
    );

    auto fixed_phi_map = collect_fixed_node_phi_map(sim.fixed_boudary_node_list, sim.phi, sim.node_number);
    propagate_periodic_fixed_phi(
        fixed_phi_map, sim.node_number, sim.dimension, sim.node, sim.global_edge, sim.periodic_edge_index_pairs
    );

    std::vector<std::pair<std::size_t, T1>> pairs(fixed_phi_map.begin(), fixed_phi_map.end());
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    std::size_t last_node_id = sim.node_number - 1;
    for (const auto& [node_id, _] : pairs) {
        if (node_id != last_node_id) {
            const std::size_t offset_a = node_id * sim.dimension;
            const std::size_t offset_b = last_node_id * sim.dimension;
            for (std::size_t d = 0; d < sim.dimension; ++d) {
                std::swap(sim.node[offset_a + d], sim.node[offset_b + d]);
            }
            swap_node_indices(node_id, last_node_id, sim.triangle_nodes);
            swap_node_indices(node_id, last_node_id, sim.global_edge);
        }
        if (last_node_id == 0) {
            break;
        }
        --last_node_id;
    }

    sim.fixed_node_number = pairs.size();
    sim.free_node_number  = sim.node_number - sim.fixed_node_number;

    sim.fixed_boudary_node_list.resize(sim.fixed_node_number);
    sim.phi.resize(sim.fixed_node_number);

    #pragma omp parallel for schedule(static) if(sim.fixed_node_number >= 16384)
    for (std::size_t k = 0; k < sim.fixed_node_number; ++k) {
        sim.fixed_boudary_node_list[k] = sim.free_node_number + k;
        sim.phi[k] = pairs[sim.fixed_node_number - 1 - k].second;
    }
}

template void move_fixed_nodes_to_end<double>(doggo_pipi<double>&);
template void move_fixed_nodes_to_end<float>(doggo_pipi<float>&);

} // namespace pic::geometry
