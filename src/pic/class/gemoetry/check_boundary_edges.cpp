#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace pic::geometry::check {

template <typename T1>
void boundary_edges(doggo_pipi<T1>& sim) {
    pic::check::expect(
        sim.free_node_number > 0,
        "Boundary Setup Error: free_node_number == 0 (all mesh nodes are fixed)."
    );

    if (sim.periodic_edge_index_pairs.empty() && sim.rebounce_edge_index_list.empty()) {
        return;
    }

    pic::check::expect(
        !sim.global_edge.empty() && (sim.global_edge.size() % 2 == 0),
        "Boundary Error: sim.global_edge must be non-empty and a multiple of 2 when boundary edges are specified."
    );
    pic::check::expect(
        sim.periodic_edge_index_pairs.size() % 2 == 0,
        "Boundary Error: sim.periodic_edge_index_pairs length must be even."
    );

    const std::size_t num_edges = sim.global_edge.size() / 2;

    auto edge_delta = [&](std::size_t edge_id) -> std::pair<double, double> {
        const std::size_t n0 = sim.global_edge[edge_id * 2];
        const std::size_t n1 = sim.global_edge[edge_id * 2 + 1];
        if (n0 == n1) {
            return {0.0, 0.0};
        }
        const double dx = static_cast<double>(sim.node[n1 * sim.dimension])     - static_cast<double>(sim.node[n0 * sim.dimension]);
        const double dy = static_cast<double>(sim.node[n1 * sim.dimension + 1]) - static_cast<double>(sim.node[n0 * sim.dimension + 1]);
        return {dx, dy};
    };

    std::vector<std::uint8_t> edge_role(num_edges, 0);
    constexpr double rel_tol = std::is_same_v<T1, float> ? 1.0e-3 : 1.0e-5;

    for (std::size_t i = 0; i + 1 < sim.periodic_edge_index_pairs.size(); i += 2) {
        const std::size_t e0 = sim.periodic_edge_index_pairs[i];
        const std::size_t e1 = sim.periodic_edge_index_pairs[i + 1];

        pic::check::expect(
            e0 < num_edges && e1 < num_edges,
            "Boundary Error: periodic edge pair [{}, {}] out of range of global_edge ({}).",
            e0, e1, num_edges
        );
        pic::check::expect(e0 != e1, "Boundary Error: periodic edge #{} cannot be paired with itself.", e0);
        pic::check::expect(
            edge_role[e0] == 0 && edge_role[e1] == 0,
            "Boundary Error: periodic edge #{} is registered multiple times in periodic_edge_index_pairs.",
            (edge_role[e0] != 0) ? e0 : e1
        );

        const auto [dx0, dy0] = edge_delta(e0);
        const auto [dx1, dy1] = edge_delta(e1);
        const double len0 = std::hypot(dx0, dy0);
        const double len1 = std::hypot(dx1, dy1);

        pic::check::expect(
            std::isfinite(len0) && std::isfinite(len1) && len0 > 0.0 && len1 > 0.0,
            "Boundary Error: degenerate or zero-length periodic edge in pair [{}, {}].",
            e0, e1
        );
        pic::check::expect(
            std::abs(len0 - len1) <= rel_tol * std::max(len0, len1),
            "Boundary Error: periodic edge pair [{}, {}] lengths mismatch ({} vs {}).",
            e0, e1, len0, len1
        );
        pic::check::expect(
            std::abs(dx0 * dy1 - dy0 * dx1) <= rel_tol * len0 * len1,
            "Boundary Error: periodic edge pair [{}, {}] are not parallel.",
            e0, e1
        );

        edge_role[e0] = 1;
        edge_role[e1] = 1;
    }

    for (std::size_t edge_id : sim.rebounce_edge_index_list) {
        pic::check::expect(
            edge_id < num_edges,
            "Boundary Error: rebounce edge ID {} out of range of global_edge ({}).",
            edge_id, num_edges
        );
        pic::check::expect(
            edge_role[edge_id] != 1,
            "Boundary Error: edge #{} is registered as both periodic and rebounce.",
            edge_id
        );
        pic::check::expect(
            edge_role[edge_id] != 2,
            "Boundary Error: rebounce wall edge #{} is registered multiple times in rebounce_edge_index_list.",
            edge_id
        );

        const auto [dx, dy] = edge_delta(edge_id);
        const double len = std::hypot(dx, dy);
        pic::check::expect(
            std::isfinite(len) && len > 0.0,
            "Boundary Error: degenerate or zero-length rebounce wall edge #{}.",
            edge_id
        );
        edge_role[edge_id] = 2;
    }
}

template void boundary_edges<double>(doggo_pipi<double>&);
template void boundary_edges<float>(doggo_pipi<float>&);

} // namespace pic::geometry::check
