#ifndef PIC_CLASS_DISJOINT_SET_H
#define PIC_CLASS_DISJOINT_SET_H

#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace pic_topology {

struct DisjointSet {
    std::vector<std::size_t> parent;
    std::vector<std::size_t> size;

    explicit DisjointSet(std::size_t n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    std::size_t find(std::size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (size[a] < size[b]) {
            std::swap(a, b);
        }
        parent[b] = a;
        size[a] += size[b];
    }
};

} // namespace pic_topology

#endif // PIC_CLASS_DISJOINT_SET_H
