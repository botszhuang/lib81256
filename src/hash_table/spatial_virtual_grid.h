#ifndef HASH_TABLE_SPATIAL_HASH_VIRTUAL_GRID_H
#define HASH_TABLE_SPATIAL_HASH_VIRTUAL_GRID_H
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#include "llvm/llvm_ir.h"

class csr_hash_class;

namespace spatial_virtual_grid {
    template<typename T1>
    struct vGridConfig {
        T1 dx;
        T1 dy;
        T1 min_x;
        T1 min_y;
        T1 max_x;
        T1 max_y;
        size_t num_cells_x;
        size_t num_cells_y;
    };

    template<typename P1>
    inline auto compute_expanded_bounds(const P1& points) {
        if (points.size() < 2) {
            throw std::runtime_error("compute_expanded_bounds requires at least one 2D point.");
        }

        auto min_x = points[0];
        auto min_y = points[1];
        auto max_x = points[0];
        auto max_y = points[1];

        for (size_t i = 0; i + 1 < points.size(); i += 2) {
            if (points[i]     < min_x) min_x = points[i];
            if (points[i + 1] < min_y) min_y = points[i + 1];
            if (points[i]     > max_x) max_x = points[i];
            if (points[i + 1] > max_y) max_y = points[i + 1];
        }

        using T1 = std::decay_t<decltype(min_x)>;            
        T1 d_x = max_x - min_x;
        T1 d_y = max_y - min_y;
        
        d_x = (d_x * T1(0.01)) ;
        d_y = (d_y * T1(0.01)) ;

        min_x = min_x - d_x;
        min_y = min_y - d_y;
        max_x = max_x + d_x;
        max_y = max_y + d_y;
        return std::make_tuple(min_x, min_y, max_x, max_y);
    }

    template<typename P1>
    inline auto create_config(const P1& points, const size_t num_cells_x, const size_t num_cells_y) {
        const size_t nx = std::max<size_t>(1, num_cells_x);
        const size_t ny = std::max<size_t>(1, num_cells_y);
        auto [min_x, min_y, max_x, max_y] = compute_expanded_bounds(points);
        const auto dx = (max_x - min_x) / static_cast<decltype(min_x)>(nx);
        const auto dy = (max_y - min_y) / static_cast<decltype(min_y)>(ny);
        return vGridConfig<decltype(min_x)>{dx, dy, min_x, min_y, max_x, max_y, nx, ny};
    }

    inline size_t compute_grid_index(const size_t i, const size_t j, const auto& config) noexcept {
        return (i * config.num_cells_y + j);
    }

    template<typename T1, typename ConfigT>
        requires std::is_floating_point_v<T1>
    inline size_t compute_grid_index(const T1 x, const T1 y, const ConfigT& config) noexcept {
        const size_t max_ix = (config.num_cells_x > 0) ? (config.num_cells_x - 1) : 0;
        const size_t max_iy = (config.num_cells_y > 0) ? (config.num_cells_y - 1) : 0;

        const T1 inv_dx = static_cast<T1>(1.0 / static_cast<double>(config.dx));
        const T1 inv_dy = static_cast<T1>(1.0 / static_cast<double>(config.dy));

        const T1 raw_x  = (x - static_cast<T1>(config.min_x)) * inv_dx;
        const T1 raw_y  = (y - static_cast<T1>(config.min_y)) * inv_dy;
        const T1 norm_x = (raw_x > T1(0)) ? raw_x : T1(0);
        const T1 norm_y = (raw_y > T1(0)) ? raw_y : T1(0);

        const size_t i = (norm_x >= static_cast<T1>(max_ix)) ? max_ix : static_cast<size_t>(norm_x);
        const size_t j = (norm_y >= static_cast<T1>(max_iy)) ? max_iy : static_cast<size_t>(norm_y);
        return compute_grid_index(i, j, config);
    }

    template<typename T1>
    void calculate_virtual_grid_size(std::vector<uint32_t>& virtual_grid_size, const size_t node_number);

    template<typename T1>
    void validate_bucket_capacity(
        const csr_hash_class& edge_hash,
        const vGridConfig<T1>& config,
        std::array<myUint, 3>& boundary_threads,
        std::array<myUint, 3>& boundary_blocks,
        const unsigned int max_threads_z,
        const unsigned int max_threads_per_block,
        const std::string& message = "Virtual grid bucket capacity validation"
    );

    template<typename T1>
    void validate_particle_step_size(
        const std::vector<T1>& X,
        const std::vector<T1>& V,
        size_t particle_number,
        uint32_t dimension,
        T1 dt,
        const csr_hash_class& triangle_cell_hash,
        const vGridConfig<T1>& config,
        const std::vector<size_t>& triangle_nodes,
        const std::vector<T1>& nodes,
        double in_cell_eps = 1.0e-6,
        double padding_ratio = 1.0,
        const std::string& message = "Initial particle CFL step validation"
    );
} // namespace spatial_virtual_grid

namespace spatial_virtual_grid::llvm_ir {
    template <typename T1>
    llvm::Value* compute_grid_index(llvm::IRBuilder<>& b, llvm::Value* x, const spatial_virtual_grid::vGridConfig<T1>& config, llvm::Type* doubleTy, llvm::Type* intTy);
    template <typename GStruct>
    inline llvm::Value * compute_grid_index(llvm::IRBuilder<>& b, GStruct* g, llvm::Value* p0) {
        return compute_grid_index(b, p0, g->config, g->doubleTy, g->intTy);
    }
    llvm::Value* read_2d_element(llvm::IRBuilder<>& b, llvm::Type* myType, llvm::Value* table_ptr, llvm::Value* idx, const unsigned int vecType_N, const char * gep_label, const char * load_label);
    llvm::Value* read_2d_edge_indices(llvm::IRBuilder<>& b, llvm::Type* intTy, llvm::Value* table_ptr, llvm::Value* edge_idx);
    llvm::Value* read_2d_node_position(llvm::IRBuilder<>& b, llvm::Type* doubleTy, llvm::Value* table_ptr, llvm::Value* node_idx);
    template <typename GStruct>
    inline auto get_edge_vertices_position(llvm::IRBuilder<>& b, GStruct* g, llvm::Value* edge_idx) {
        auto edgevec = spatial_virtual_grid::llvm_ir::read_2d_edge_indices(b, g->intTy, g->edge_list_ptr, edge_idx);
        auto v0_idx = b.CreateExtractElement(edgevec, uint64_t(0), "e0");
        auto v1_idx = b.CreateExtractElement(edgevec, uint64_t(1), "e1");
        auto v0_xy = read_2d_node_position(b, g->doubleTy, g->node_list_ptr, v0_idx);
        auto v1_xy = read_2d_node_position(b, g->doubleTy, g->node_list_ptr, v1_idx);
        return std::make_tuple(v0_xy, v1_xy);
    }
} // namespace spatial_virtual_grid::llvm_ir

#include "csr_element.h"
#include "csr_particle.h"
#include "csr_class.h"

#endif // HASH_TABLE_SPATIAL_HASH_VIRTUAL_GRID_H
