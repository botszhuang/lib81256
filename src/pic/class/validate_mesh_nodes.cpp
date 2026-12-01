#include "class.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T1>
void Pic<T1>::validate_mesh_nodes(
    size_t n_nodes,
    uint32_t dim,
    const std::vector<T1>& nodes_vec,
    const std::vector<size_t>& tri_nodes,
    const std::vector<size_t>& edges_vec
) {
    if (n_nodes == 0 || tri_nodes.empty()) {
        return;
    }

    const size_t expected_coords = n_nodes * static_cast<size_t>(dim);
    if (nodes_vec.size() != expected_coords) {
        throw std::runtime_error(
            "Mesh Validation Error: sim.node.size() (" + std::to_string(nodes_vec.size()) +
            ") must equal node_number * dimension (" + std::to_string(expected_coords) + ")."
        );
    }

    if (tri_nodes.size() % 3 != 0) {
        throw std::runtime_error("Mesh Validation Error: sim.triangle_nodes.size() is not a multiple of 3.");
    }

    std::vector<uint8_t> used_in_tri(n_nodes, 0);
    for (size_t idx = 0; idx < tri_nodes.size(); ++idx) {
        const size_t v = tri_nodes[idx];
        if (v >= n_nodes) {
            throw std::runtime_error("Mesh Validation Error: triangle vertex index " + std::to_string(v) + " out of range.");
        }
        used_in_tri[v] = 1;
    }

    for (size_t idx = 0; idx < edges_vec.size(); ++idx) {
        const size_t v = edges_vec[idx];
        if (v >= n_nodes) {
            throw std::runtime_error("Mesh Validation Error: edge vertex index " + std::to_string(v) + " out of range.");
        }
    }

    for (size_t id = 0; id < n_nodes; ++id) {
        if (!used_in_tri[id]) {
            throw std::runtime_error(
                "Mesh Validation Error: isolated/orphan mesh node detected (id=" + std::to_string(id) + ")."
            );
        }
    }
}

template void Pic<double>::validate_mesh_nodes(
    size_t, uint32_t, const std::vector<double>&, const std::vector<size_t>&, const std::vector<size_t>&
);
template void Pic<float>::validate_mesh_nodes(
    size_t, uint32_t, const std::vector<float>&, const std::vector<size_t>&, const std::vector<size_t>&
);
