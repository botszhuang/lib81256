#include "class.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

template <typename T1>
void Pic<T1>::move_fixed_nodes_to_end() {
    free_node_number  = node_number;
    fixed_node_number = 0;

    if (node_number == 0 || dimension == 0) {
        return;
    }

    if (fixed_boudary_node_list.empty()) {
        if (!phi.empty()) {
            throw std::runtime_error("Boundary Setup Error: sim.phi must be empty when fixed_boudary_node_list is empty.");
        }
        return;
    }

    if (phi.empty()) {
        phi.assign(fixed_boudary_node_list.size(), static_cast<T1>(0));
    } else if (phi.size() != fixed_boudary_node_list.size()) {
        throw std::runtime_error("Boundary Setup Error: sim.phi.size() must match fixed_boudary_node_list.size().");
    }

    const std::size_t flat_size = node_number * static_cast<std::size_t>(dimension);
    if (node.size() < flat_size) {
        throw std::runtime_error("Boundary Setup Error: sim.node.size() is smaller than node_number * dimension.");
    }

    std::unordered_map<std::size_t, T1> fixed_phi_map;
    fixed_phi_map.reserve(fixed_boudary_node_list.size());

    for (std::size_t k = 0; k < fixed_boudary_node_list.size(); ++k) {
        const std::size_t id = fixed_boudary_node_list[k];
        if (id >= node_number) {
            throw std::runtime_error("Boundary Setup Error: fixed node index " + std::to_string(id) + " out of range.");
        }
        const T1 val = phi[k];
        auto [it, inserted] = fixed_phi_map.emplace(id, val);
        if (!inserted) {
            const T1 tol = static_cast<T1>(1e-6) * (static_cast<T1>(1) + std::abs(it->second));
            if (std::abs(val - it->second) > tol) {
                throw std::runtime_error("Boundary Setup Error: conflicting phi values for duplicate fixed node #" + std::to_string(id));
            }
        }
    }

    if (!periodic_edge_index_pairs.empty()) {
        if (periodic_edge_index_pairs.size() % 2 != 0) {
            throw std::runtime_error("Boundary Setup Error: periodic_edge_index_pairs length must be even.");
        }

        std::vector<std::size_t> parent(node_number);
        std::iota(parent.begin(), parent.end(), 0);
        auto uf_find = [&](std::size_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto uf_unite = [&](std::size_t a, std::size_t b) {
            a = uf_find(a);
            b = uf_find(b);
            if (a != b) parent[b] = a;
        };

        for (std::size_t i = 0; i + 1 < periodic_edge_index_pairs.size(); i += 2) {
            const auto e0_idx = periodic_edge_index_pairs[i];
            const auto e1_idx = periodic_edge_index_pairs[i + 1];
            if (e0_idx * 2 + 1 >= global_edge.size() || e1_idx * 2 + 1 >= global_edge.size()) {
                throw std::runtime_error("Boundary Setup Error: periodic edge index out of range of global_edge.");
            }

            auto e0_n0 = global_edge[e0_idx * 2];
            auto e0_n1 = global_edge[e0_idx * 2 + 1];
            auto e1_n0 = global_edge[e1_idx * 2];
            auto e1_n1 = global_edge[e1_idx * 2 + 1];

            const auto e0_vx = node[e0_n1 * dimension]     - node[e0_n0 * dimension];
            const auto e0_vy = node[e0_n1 * dimension + 1] - node[e0_n0 * dimension + 1];
            const auto e1_vx = node[e1_n1 * dimension]     - node[e1_n0 * dimension];
            const auto e1_vy = node[e1_n1 * dimension + 1] - node[e1_n0 * dimension + 1];

            if ((e0_vx * e1_vx + e0_vy * e1_vy) < static_cast<T1>(0)) {
                std::swap(e1_n0, e1_n1);
            }

            if (e0_n0 < node_number && e1_n0 < node_number) uf_unite(e0_n0, e1_n0);
            if (e0_n1 < node_number && e1_n1 < node_number) uf_unite(e0_n1, e1_n1);
        }

        std::unordered_map<std::size_t, std::pair<std::size_t, T1>> root_to_fixed;
        for (const auto& [id, val] : fixed_phi_map) {
            const auto r = uf_find(id);
            auto [it, inserted] = root_to_fixed.emplace(r, std::make_pair(id, val));
            if (!inserted) {
                const T1 ref_phi = it->second.second;
                const T1 tol = static_cast<T1>(1e-6) * (static_cast<T1>(1) + std::abs(ref_phi));
                if (std::abs(val - ref_phi) > tol) {
                    throw std::runtime_error(
                        "Boundary Setup Error: conflicting phi on periodic partner nodes #" +
                        std::to_string(it->second.first) + " and #" + std::to_string(id)
                    );
                }
            }
        }

        std::size_t auto_added = 0;
        for (std::size_t id = 0; id < node_number; ++id) {
            if (fixed_phi_map.find(id) == fixed_phi_map.end()) {
                auto it = root_to_fixed.find(uf_find(id));
                if (it != root_to_fixed.end()) {
                    fixed_phi_map.emplace(id, it->second.second);
                    ++auto_added;
                }
            }
        }
        if (auto_added > 0) {
            std::printf("[Info] Auto-added %zu periodic partner node(s) to fixed_boudary_node_list to preserve periodicity.\n", auto_added);
        }
    }

    std::vector<std::pair<std::size_t, T1>> pairs(fixed_phi_map.begin(), fixed_phi_map.end());
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    auto swap_node_id_f = [](std::size_t old_id, std::size_t new_id, auto& vec) {
        #pragma omp parallel for schedule(static) if(vec.size() >= 16384)
        for (std::size_t idx = 0; idx < vec.size(); ++idx) {
            if (vec[idx] == old_id) {
                vec[idx] = new_id;
            } else if (vec[idx] == new_id) {
                vec[idx] = old_id;
            }
        }
    };

    std::size_t last_node_id = node_number - 1;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto node_id = pairs[i].first;

        if (node_id != last_node_id) {
            const std::size_t offset_a = node_id * dimension;
            const std::size_t offset_b = last_node_id * dimension;

            for (std::size_t d = 0; d < dimension; ++d) {
                std::swap(node[offset_a + d], node[offset_b + d]);
            }

            swap_node_id_f(node_id, last_node_id, triangle_nodes);
            swap_node_id_f(node_id, last_node_id, global_edge);
        }

        if (last_node_id == 0) {
            break;
        }
        --last_node_id;
    }

    fixed_node_number = pairs.size();
    free_node_number  = node_number - fixed_node_number;

    fixed_boudary_node_list.resize(fixed_node_number);
    phi.resize(fixed_node_number);

    #pragma omp parallel for schedule(static) if(fixed_node_number >= 16384)
    for (std::size_t k = 0; k < fixed_node_number; ++k) {
        fixed_boudary_node_list[k] = free_node_number + k;
        phi[k] = pairs[fixed_node_number - 1 - k].second;
    }
}

template void Pic<double>::move_fixed_nodes_to_end();
template void Pic<float>::move_fixed_nodes_to_end();
