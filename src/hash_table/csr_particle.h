#ifndef HASH_TABLE_CSR_PARTICLE_H
#define HASH_TABLE_CSR_PARTICLE_H
#include <cstddef>
#include <vector>


#include "spatial_virtual_grid.h"
#include "csr_generics.h"

namespace spatial_virtual_grid {

    inline void populate_2D_particle_histogram( std::vector<std::vector<size_t>>& particle_idx_in_v_grid, const auto& particles, const auto& config ) {
        
        // 2D :(x, y) pairs in particles array
        for ( auto idx = 0 ; idx < particles.size(); idx +=2 ) {
            auto x = particles[idx];
            auto y = particles[idx+1];
            const size_t v_grid_idx = compute_grid_index(x, y, config);
            particle_idx_in_v_grid[v_grid_idx].push_back(idx / 2);
        }
    }
    inline auto build_particle_hash_table( const auto& particles, const auto config) {
        auto histogram_logic = [&](std::vector<std::vector<size_t>>& grid_data) {
            populate_2D_particle_histogram( grid_data, particles, config);
        };
        return CSR::generics(config, histogram_logic);
    }
}

// namespace spatial_virtual_grid

#endif // HASH_TABLE_CSR_PARTICLE_H