#include "spatial_virtual_grid.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace spatial_virtual_grid {

template <typename T1>
void calculate_virtual_grid_size(std::vector<uint32_t>& virtual_grid_size, const size_t node_number) {
    printf("running %s ...\n", __FUNCTION__);

    if (!virtual_grid_size.empty()) {
        if (virtual_grid_size.size() < 2) {
            const uint32_t g = std::max<uint32_t>(1u, virtual_grid_size[0]);
            virtual_grid_size = { g, g };
        } else {
            virtual_grid_size[0] = std::max<uint32_t>(1u, virtual_grid_size[0]);
            virtual_grid_size[1] = std::max<uint32_t>(1u, virtual_grid_size[1]);
        }
        return;
    }

    const size_t raw_a = static_cast<size_t>(std::sqrt(static_cast<double>(node_number)) / 2.0);
    const uint32_t a   = static_cast<uint32_t>(std::max<size_t>(1, raw_a));

    virtual_grid_size = { a, a };

    printf("Auto-configured Virtual Grid: %u x %u \n",
        virtual_grid_size[0],
        virtual_grid_size[1]
    );
}

template void calculate_virtual_grid_size<double>(std::vector<uint32_t>& virtual_grid_size, const size_t node_number);
template void calculate_virtual_grid_size<float>(std::vector<uint32_t>& virtual_grid_size, const size_t node_number);

} // namespace spatial_virtual_grid
