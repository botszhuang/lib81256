#include "class.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

template <typename T1>
void Pic<T1>::check_boundary_edges() {
    if (free_node_number == 0) {
        throw std::runtime_error(
            "Boundary Setup Error: free_node_number == 0 (all mesh nodes are fixed)."
        );
    }

    if (fixed_node_number == 0 && !triangle_nodes.empty() && !charge.empty()) {
        double net_q     = 0.0;
        double sum_abs_q = 0.0;
        const size_t n_q = std::min(particle_number, charge.size());
        for (size_t i = 0; i < n_q; ++i) {
            const double q_i = static_cast<double>(charge[i]);
            net_q     += q_i;
            sum_abs_q += std::abs(q_i);
        }
        if (sum_abs_q > 0.0 && std::abs(net_q) > 1.0e-9 * sum_abs_q) {
            char q_buf[32]{};
            std::snprintf(q_buf, sizeof(q_buf), "%.6e", net_q);
            throw std::runtime_error(
                std::string("Boundary Setup Error: fixed_boudary_node_list is empty (pure Periodic/Neumann BC), ") +
                "but net particle charge (" + q_buf + ") != 0. "
                "By Gauss's Law, Poisson equation has no solution and Jacobi phi will diverge. "
                "Please fix at least one boundary node potential or use a charge-neutral plasma."
            );
        }
    }

    if (periodic_edge_index_pairs.empty() && rebounce_edge_index_list.empty()) {
        return;
    }

    if (global_edge.empty() || global_edge.size() % 2 != 0) {
        throw std::runtime_error(
            "Boundary Error: sim.global_edge must be non-empty and a multiple of 2 when boundary edges are specified."
        );
    }

    const size_t num_edges = global_edge.size() / 2;

    auto edge_len = [&](size_t e_id) -> double {
        const size_t n0 = global_edge[e_id * 2];
        const size_t n1 = global_edge[e_id * 2 + 1];
        if (n0 == n1) return 0.0;
        const double dx = static_cast<double>(node[n1 * dimension])     - static_cast<double>(node[n0 * dimension]);
        const double dy = static_cast<double>(node[n1 * dimension + 1]) - static_cast<double>(node[n0 * dimension + 1]);
        return std::hypot(dx, dy);
    };

    std::vector<uint8_t> edge_role(num_edges, 0); // 1: periodic, 2: rebounce
    constexpr double rel_tol = std::is_same_v<T1, float> ? 1.0e-3 : 1.0e-5;

    if (periodic_edge_index_pairs.size() % 2 != 0) {
        throw std::runtime_error(
            "Boundary Error: sim.periodic_edge_index_pairs length must be even."
        );
    }

    for (size_t i = 0; i + 1 < periodic_edge_index_pairs.size(); i += 2) {
        const size_t e0 = periodic_edge_index_pairs[i];
        const size_t e1 = periodic_edge_index_pairs[i + 1];

        if (e0 >= num_edges || e1 >= num_edges) {
            throw std::runtime_error(
                "Boundary Error: periodic edge pair [" + std::to_string(e0) + ", " +
                std::to_string(e1) + "] out of range of global_edge (" + std::to_string(num_edges) + ")."
            );
        }
        if (e0 == e1) {
            throw std::runtime_error(
                "Boundary Error: periodic edge #" + std::to_string(e0) + " cannot be paired with itself."
            );
        }
        if (edge_role[e0] != 0 || edge_role[e1] != 0) {
            const size_t dup_id = (edge_role[e0] != 0) ? e0 : e1;
            throw std::runtime_error(
                "Boundary Error: periodic edge #" + std::to_string(dup_id) +
                " is registered multiple times in periodic_edge_index_pairs."
            );
        }

        const double l0 = edge_len(e0);
        const double l1 = edge_len(e1);
        if (!(l0 > 0.0) || !(l1 > 0.0) || !std::isfinite(l0) || !std::isfinite(l1)) {
            throw std::runtime_error(
                "Boundary Error: degenerate or zero-length periodic edge in pair [" +
                std::to_string(e0) + ", " + std::to_string(e1) + "]."
            );
        }
        if (std::abs(l0 - l1) > rel_tol * std::max(l0, l1)) {
            throw std::runtime_error(
                "Boundary Error: periodic edge pair [" + std::to_string(e0) + ", " +
                std::to_string(e1) + "] lengths mismatch (" + std::to_string(l0) + " vs " + std::to_string(l1) + ")."
            );
        }

        edge_role[e0] = 1;
        edge_role[e1] = 1;
    }

    for (size_t e_id : rebounce_edge_index_list) {
        if (e_id >= num_edges) {
            throw std::runtime_error(
                "Boundary Error: rebounce edge ID " + std::to_string(e_id) +
                " out of range of global_edge (" + std::to_string(num_edges) + ")."
            );
        }
        if (edge_role[e_id] == 1) {
            throw std::runtime_error(
                "Boundary Error: edge #" + std::to_string(e_id) +
                " is registered as both periodic and rebounce."
            );
        }
        if (edge_role[e_id] == 2) {
            throw std::runtime_error(
                "Boundary Error: rebounce wall edge #" + std::to_string(e_id) +
                " is registered multiple times in rebounce_edge_index_list."
            );
        }
        const double len = edge_len(e_id);
        if (!(len > 0.0) || !std::isfinite(len)) {
            throw std::runtime_error(
                "Boundary Error: degenerate or zero-length rebounce wall edge #" + std::to_string(e_id) + "."
            );
        }
        edge_role[e_id] = 2;
    }
}

template void Pic<double>::check_boundary_edges();
template void Pic<float>::check_boundary_edges();
