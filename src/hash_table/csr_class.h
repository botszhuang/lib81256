#ifndef HASH_TABLE_CSR_CLASS_H
#define HASH_TABLE_CSR_CLASS_H
#include <vector>
#include "csr_element.h"

class csr_hash_class {
public:
    csr_hash_class() {}
    ~csr_hash_class() {}
    std::vector<size_t> index;
    std::vector<size_t> table;

    void build_2d_edge_hash_table(const auto& edges, const auto& nodes, const auto config , const double padding_ratio = 1.0) {
        index.clear();
        table.clear();
        auto [idx, tbl] = spatial_virtual_grid::build_element_hash_table(edges, nodes, config, padding_ratio, 2, 2);
        this->index = std::move(idx);
        this->table = std::move(tbl);
    }

    void build_2d_triangle_hash_table(const auto& triangles, const auto& nodes, const auto config, const double padding_ratio = 0.1) {
        index.clear();
        table.clear();
        auto [idx, tbl] = spatial_virtual_grid::build_element_hash_table(triangles, nodes, config, padding_ratio, 3, 2);
        this->index = std::move(idx);
        this->table = std::move(tbl);
    }
};
#endif // HASH_TABLE_CSR_CLASS_H
