#include "class.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <utility>
#include <vector>
#include <unordered_map>
#include <numeric>

inline auto deduplication(const std::vector<size_t>& periodic_edge_node_list, std::vector<size_t>& periodic_node_pairs) {
    const size_t pair_step = 4; // 每次處理兩條週期邊 (每條邊 2 個節點 = 4 個 size_t)
    const size_t usable_end = (periodic_edge_node_list.size() / pair_step) * pair_step;

    std::vector<std::pair<size_t, size_t>> unique_pairs;
    unique_pairs.reserve(usable_end / 2);

    for (size_t idx = 0; idx < usable_end; idx += pair_step) {
        size_t u0 = periodic_edge_node_list[idx];
        size_t v0 = periodic_edge_node_list[idx + 2];
        if (u0 > v0) std::swap(u0, v0);
        unique_pairs.emplace_back(u0, v0);

        size_t u1 = periodic_edge_node_list[idx + 1];
        size_t v1 = periodic_edge_node_list[idx + 3];
        if (u1 > v1) std::swap(u1, v1);
        unique_pairs.emplace_back(u1, v1);
    }

    std::sort(unique_pairs.begin(), unique_pairs.end());
    unique_pairs.erase(std::unique(unique_pairs.begin(), unique_pairs.end()), unique_pairs.end());

    periodic_node_pairs.resize(unique_pairs.size() * 2);
    #pragma omp parallel for schedule(static) if(unique_pairs.size() >= 16384)
    for (size_t k = 0; k < unique_pairs.size(); ++k) {
        periodic_node_pairs[k * 2]     = unique_pairs[k].first;
        periodic_node_pairs[k * 2 + 1] = unique_pairs[k].second;
    }

    return unique_pairs;
}

struct UnionFind {
    std::vector<size_t> parent;
    std::vector<size_t> sz;

    explicit UnionFind(size_t n) : parent(n), sz(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    size_t find(size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (sz[a] < sz[b]) std::swap(a, b);
        parent[b] = a;
        sz[a] += sz[b];
    }
};

inline auto disjoint_sets(
    const std::vector<size_t>& periodic_edge_node_list,
    std::vector<size_t>& periodic_node_pairs,
    const size_t num_total_nodes
) {
    printf("running %s ...\n", __FUNCTION__);

    if (periodic_edge_node_list.size() % 4 != 0) {
        fprintf(stderr, "Periodic edge node list size must be a multiple of 4.\n");
    }

    auto unique_pairs = deduplication(periodic_edge_node_list, periodic_node_pairs);

    UnionFind uf(num_total_nodes);
    std::vector<bool> active(num_total_nodes, false);

    for (const auto& [u, v] : unique_pairs) {
        if (u < num_total_nodes && v < num_total_nodes) {
            active[u] = true;
            active[v] = true;
            uf.unite(u, v);
        }
    }

    std::unordered_map<size_t, std::vector<size_t>> root_to_nodes;
    for (size_t id = 0; id < num_total_nodes; ++id) {
        if (active[id]) {
            root_to_nodes[uf.find(id)].push_back(id);
        }
    }

    std::vector<std::vector<size_t>> groups;
    groups.reserve(root_to_nodes.size());

    for (auto& [root, nodes] : root_to_nodes) {
        std::sort(nodes.begin(), nodes.end());
        groups.push_back(std::move(nodes));
    }

    std::sort(groups.begin(), groups.end(),
              [](const auto& a, const auto& b) {
                  if (a.size() != b.size()) return a.size() < b.size();
                  return a < b;
              });

    return groups;
}

template <typename T1>
void Pic<T1>::init_periodic_node_color(
    const std::vector<size_t>& edge_node_list,
    std::vector<size_t>& node_pairs,
    size_t num_total_nodes
) {
    printf("running %s ...\n", __FUNCTION__);

    auto groups = disjoint_sets(
        edge_node_list,
        node_pairs,
        num_total_nodes
    );

    periodic_node_color.clear();
    if (groups.empty()) { return; }

    codegen::weight::periodic::color current_color;
    
    current_color.element_size = groups[0].size();
    current_color.index_list.clear();
    current_color.index_list.insert(current_color.index_list.end(), groups[0].begin(), groups[0].end());

    for (size_t i = 1; i < groups.size(); ++i) {
        
        const size_t sz = groups[i].size();

        if (current_color.element_size != sz) {
            periodic_node_color.push_back(std::move(current_color));
            current_color = codegen::weight::periodic::color{
                .element_size = sz,
                .index_list = {}
            };
        }

        current_color.index_list.insert(current_color.index_list.end(), groups[i].begin(), groups[i].end());
    }

    periodic_node_color.push_back(std::move(current_color));
}

template void Pic<double>::init_periodic_node_color(const std::vector<size_t>&, std::vector<size_t>&, size_t);
template void Pic<float>::init_periodic_node_color(const std::vector<size_t>&, std::vector<size_t>&, size_t);
