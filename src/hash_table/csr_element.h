#ifndef HASH_TABLE_CSR_ELEMENT_H
#define HASH_TABLE_CSR_ELEMENT_H

#include <cstddef>
#include <functional>
#include <vector>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <type_traits>

#include "spatial_virtual_grid.h"
#include "csr_generics.h"

namespace spatial_virtual_grid {

    inline void populate_element_histogram(
        std::vector<std::vector<size_t>>& element_idx_in_v_grid,
        const auto& elements,
        const auto& nodes,
        const auto config,
        const unsigned int nodes_per_element,
        const double padding_ratio = 0.1,
        const unsigned int coord_dim = 2
    ) {
        using CoordT = std::decay_t<decltype(nodes[0])>;

        auto m_func = [](auto val) {
            return std::max(CoordT(0), static_cast<CoordT>(val));
        };
        auto c_func = [](auto a, size_t b) {
            return std::clamp(static_cast<size_t>(a), static_cast<size_t>(0), b);
        };

        const size_t num_elements = elements.size() / nodes_per_element;

        for (size_t elem_idx = 0; elem_idx < num_elements; ++elem_idx) {
            const size_t elem_offset = elem_idx * nodes_per_element;
            const size_t first_node = elements[elem_offset];

            auto min_x = nodes[first_node * coord_dim];
            auto max_x = min_x;
            auto min_y = nodes[first_node * coord_dim + 1];
            auto max_y = min_y;

            for (unsigned int v = 1; v < nodes_per_element; ++v) {
                const size_t node_idx = elements[elem_offset + v];
                const auto px = nodes[node_idx * coord_dim];
                const auto py = nodes[node_idx * coord_dim + 1];

                min_x = std::min(min_x, px);
                max_x = std::max(max_x, px);
                min_y = std::min(min_y, py);
                max_y = std::max(max_y, py);
            }

            // Bounding Box 外擴 (Padding)
            auto dx = max_x - min_x;
            auto dy = max_y - min_y;
            auto Len = static_cast<CoordT>(padding_ratio) * std::sqrt((dx * dx) + (dy * dy));
            auto pad_x = Len;
            auto pad_y = Len;

            const CoordT inv_dx = static_cast<CoordT>(1.0 / static_cast<double>(config.dx));
            const CoordT inv_dy = static_cast<CoordT>(1.0 / static_cast<double>(config.dy));

            auto raw_min_x = m_func((min_x - pad_x - static_cast<CoordT>(config.min_x)) * inv_dx);
            auto raw_max_x = m_func((max_x + pad_x - static_cast<CoordT>(config.min_x)) * inv_dx);
            auto raw_min_y = m_func((min_y - pad_y - static_cast<CoordT>(config.min_y)) * inv_dy);
            auto raw_max_y = m_func((max_y + pad_y - static_cast<CoordT>(config.min_y)) * inv_dy);

            size_t min_idx_x = c_func(raw_min_x, config.num_cells_x - 1);
            size_t max_idx_x = c_func(raw_max_x, config.num_cells_x - 1);
            size_t min_idx_y = c_func(raw_min_y, config.num_cells_y - 1);
            size_t max_idx_y = c_func(raw_max_y, config.num_cells_y - 1);

            for (size_t i = min_idx_x; i <= max_idx_x; ++i) {
                for (size_t j = min_idx_y; j <= max_idx_y; ++j) {
                    size_t v_grid_idx = compute_grid_index(i, j, config);
                    element_idx_in_v_grid[v_grid_idx].push_back(elem_idx);
                }
            }
        }
    }

    inline auto build_element_hash_table(
        const auto& elements,
        const auto& nodes,
        const auto config,
        const double padding_ratio = 0.1,
        const unsigned int nodes_per_element = 2,
        const unsigned int coord_dim = 2
    ) {
        auto histogram_logic = [&](std::vector<std::vector<size_t>>& grid_data) {
            populate_element_histogram(grid_data, elements, nodes, config, nodes_per_element, padding_ratio, coord_dim);
        };
        return CSR::generics(config, histogram_logic);
    }

} // namespace spatial_virtual_grid

#endif // HASH_TABLE_CSR_ELEMENT_H
