#ifndef PIC_CLASS_GEOMETRY_PIC_GEOMETRY_H
#define PIC_CLASS_GEOMETRY_PIC_GEOMETRY_H

#include <cstddef>
#include <cstdint>
#include <vector>
#include "hash_table/spatial_virtual_grid.h"

template <typename T1>
class doggo_pipi;

namespace pic::geometry::check {

template <typename T1>
void grid_size(const doggo_pipi<T1>& sim);

template <typename T1>
void boundary_edges(doggo_pipi<T1>& sim);

template <typename T1>
void hash_table(doggo_pipi<T1>& sim, const spatial_virtual_grid::vGridConfig<T1>& config);

template <typename T1>
void mesh_nodes(
    std::size_t node_number,
    std::uint32_t dimension,
    const std::vector<T1>& node,
    const std::vector<std::size_t>& triangle_nodes,
    const std::vector<std::size_t>& global_edge
);

} // namespace pic::geometry::check

namespace pic::geometry {

template <typename T1>
void move_fixed_nodes_to_end(doggo_pipi<T1>& sim);

template <typename T1>
void init_periodic_edge_node_list_and_shift_vectors(doggo_pipi<T1>& sim);

template <typename T1>
void init_rebounce_edge_node_list(doggo_pipi<T1>& sim);

template <typename T1>
void init_periodic_node_color(
    doggo_pipi<T1>& sim,
    const std::vector<std::size_t>& edge_node_list,
    std::vector<std::size_t>& node_pairs,
    std::size_t num_total_nodes
);

} // namespace pic::geometry

namespace pic::geometry::print {

template <typename T1>
void nodes_reordered(const doggo_pipi<T1>& sim);

template <typename T1>
void triangles_reordered(const doggo_pipi<T1>& sim);

template <typename T1>
void edges_reordered(const doggo_pipi<T1>& sim);

template <typename T1>
void reordered_mesh(const doggo_pipi<T1>& sim);

} // namespace pic::geometry::print

#endif // PIC_CLASS_GEOMETRY_PIC_GEOMETRY_H
