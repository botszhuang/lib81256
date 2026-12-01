#include "class.h"

template <typename T1>
void Pic<T1>::check_hash_table(const spatial_virtual_grid::vGridConfig<T1>& config) {
    
    // 週期邊界 Hash Table
    init_periodic_edge_node_list_and_shift_vectors();
    if (!periodic_edge_node_list.empty()) {
        periodic_edge_hash.build_2d_edge_hash_table(periodic_edge_node_list, node, config, boundary_padding_ratio);
        spatial_virtual_grid::validate_bucket_capacity(periodic_edge_hash, config, periodic_boundary_threads, max_threads_z, max_threads_per_block);
    }

    // 反射邊界 Hash Table
    init_rebounce_edge_node_list();
    if (!rebounce_edge_node_list.empty()) {
        rebounce_edge_hash.build_2d_edge_hash_table(rebounce_edge_node_list, node, config, boundary_padding_ratio);
        spatial_virtual_grid::validate_bucket_capacity(rebounce_edge_hash, config, rebounce_boundary_threads, max_threads_z, max_threads_per_block);
    }

    // 三角形網格 Hash Table 與局部 CFL 步長檢查
    triangle_cell_hash.build_2d_triangle_hash_table(triangle_nodes, node, config, virtual_box_padding_ratio);
    spatial_virtual_grid::validate_bucket_capacity(triangle_cell_hash, config, weight_threads, max_threads_z, max_threads_per_block);
    const bool has_any_boundary = !periodic_edge_node_list.empty() || !rebounce_edge_node_list.empty();
    const double step_pad_ratio = has_any_boundary ? static_cast<double>(boundary_padding_ratio) : 1.0;
    spatial_virtual_grid::validate_particle_step_size(
        X, V, particle_number, dimension, dt,
        triangle_cell_hash, config, triangle_nodes, node,
        static_cast<double>(in_cell_eps), step_pad_ratio
    );
}

template void Pic<double>::check_hash_table(const spatial_virtual_grid::vGridConfig<double>&);
template void Pic<float>::check_hash_table(const spatial_virtual_grid::vGridConfig<float>&);
