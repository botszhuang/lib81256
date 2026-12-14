#include "pic_gemoetry.h"
#include "class.h"
#include "check/check_helper.h"
#include <cstddef>

namespace pic::geometry::check {

template <typename T1>
void grid_size(const doggo_pipi<T1>& sim) {
    if (!sim.virtual_grid_size.empty()) {
        pic::check::expect(
            sim.virtual_grid_size.size() <= 2,
            "Input Error: sim.virtual_grid_size cannot have more than 2 dimensions."
        );
        const std::size_t gx = sim.virtual_grid_size[0];
        const std::size_t gy = (sim.virtual_grid_size.size() == 2) ? sim.virtual_grid_size[1] : gx;
        constexpr std::size_t max_virtual_grid_buckets = 4194304ULL;
        pic::check::expect(
            gx > 0 && gy > 0 && gx <= max_virtual_grid_buckets / gy,
            "Input Error: sim.virtual_grid_size [{}, {}] must be non-zero and total buckets <= {}.",
            gx, gy, max_virtual_grid_buckets
        );
    }

    pic::check::expect(sim.node_number > 0 && !sim.node.empty(), "Input Error: mesh nodes cannot be empty.");
    pic::check::validate_size(
        sim.node,
        sim.node_number * static_cast<std::size_t>(sim.dimension),
        "node",
        "node_number * dimension"
    );
    pic::check::validate_all_finite(sim.node, "coordinate in sim.node");
    pic::check::validate_all_finite(sim.phi, "potential in sim.phi");

    pic::check::expect(!sim.triangle_nodes.empty(), "Input Error: sim.triangle_nodes cannot be empty.");
    if (!sim.global_edge.empty()) {
        pic::check::expect(
            sim.global_edge.size() % 2 == 0,
            "Input Error: sim.global_edge.size() must be a multiple of 2."
        );
    }
}

template void grid_size<double>(const doggo_pipi<double>&);
template void grid_size<float>(const doggo_pipi<float>&);

} // namespace pic::geometry::check
