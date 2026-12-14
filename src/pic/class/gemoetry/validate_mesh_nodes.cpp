#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pic::geometry::check {

template <typename T1>
void mesh_nodes(
    std::size_t node_number,
    std::uint32_t dimension,
    const std::vector<T1>& node,
    const std::vector<std::size_t>& triangle_nodes,
    const std::vector<std::size_t>& global_edge
) {
    if (node_number == 0 || triangle_nodes.empty()) {
        return;
    }

    pic::check::validate_size(
        node, node_number * static_cast<std::size_t>(dimension), "node", "node_number * dimension"
    );
    pic::check::expect(
        triangle_nodes.size() % 3 == 0,
        "Mesh Validation Error: sim.triangle_nodes.size() is not a multiple of 3."
    );

    std::vector<std::uint8_t> used_in_tri(node_number, 0);
    for (std::size_t v : triangle_nodes) {
        pic::check::expect(v < node_number, "Mesh Validation Error: triangle vertex index {} out of range.", v);
        used_in_tri[v] = 1;
    }

    for (std::size_t v : global_edge) {
        pic::check::expect(v < node_number, "Mesh Validation Error: edge vertex index {} out of range.", v);
    }

    for (std::size_t id = 0; id < node_number; ++id) {
        pic::check::expect(
            used_in_tri[id] != 0,
            "Mesh Validation Error: isolated/orphan mesh node detected (id={}).",
            id
        );
    }
}

template void mesh_nodes<double>(
    std::size_t, std::uint32_t, const std::vector<double>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&
);
template void mesh_nodes<float>(
    std::size_t, std::uint32_t, const std::vector<float>&, const std::vector<std::size_t>&, const std::vector<std::size_t>&
);

} // namespace pic::geometry::check
