#include "pic_gemoetry.h"
#include "class.h"

namespace pic::geometry::check {

template <typename T1>
void hash_table(doggo_pipi<T1>& sim, const spatial_virtual_grid::vGridConfig<T1>& config) {
    pic::geometry::init_periodic_edge_node_list_and_shift_vectors(sim);
    if (!sim.periodic_edge_node_list.empty()) {
        sim.periodic_edge_hash.build_2d_edge_hash_table(
            sim.periodic_edge_node_list, sim.node, config, sim.boundary_padding_ratio
        );
        spatial_virtual_grid::validate_bucket_capacity(
            sim.periodic_edge_hash, config,
            sim.periodic_boundary0_threads, sim.periodic_boundary0_blocks,
            sim.max_threads_z, sim.max_threads_per_block,
            "Periodic boundary hash validation (BP0)"
        );
        spatial_virtual_grid::validate_bucket_capacity(
            sim.periodic_edge_hash, config,
            sim.periodic_boundary1_threads, sim.periodic_boundary1_blocks,
            sim.max_threads_z, sim.max_threads_per_block,
            "Periodic boundary hash validation (BP1)"
        );
    }

    pic::geometry::init_rebounce_edge_node_list(sim);
    if (!sim.rebounce_edge_node_list.empty()) {
        sim.rebounce_edge_hash.build_2d_edge_hash_table(
            sim.rebounce_edge_node_list, sim.node, config, sim.boundary_padding_ratio
        );
        spatial_virtual_grid::validate_bucket_capacity(
            sim.rebounce_edge_hash, config,
            sim.rebounce_boundary0_threads, sim.rebounce_boundary0_blocks,
            sim.max_threads_z, sim.max_threads_per_block,
            "Rebounce wall hash validation (BW0)"
        );
        spatial_virtual_grid::validate_bucket_capacity(
            sim.rebounce_edge_hash, config,
            sim.rebounce_boundary1_threads, sim.rebounce_boundary1_blocks,
            sim.max_threads_z, sim.max_threads_per_block,
            "Rebounce wall hash validation (BW1)"
        );
    }

    sim.triangle_cell_hash.build_2d_triangle_hash_table(
        sim.triangle_nodes, sim.node, config, sim.virtual_box_padding_ratio
    );
    spatial_virtual_grid::validate_bucket_capacity(
        sim.triangle_cell_hash, config,
        sim.weight_threads, sim.weight_blocks,
        sim.max_threads_z, sim.max_threads_per_block,
        "Triangle cell mesh hash validation (weight)"
    );
    if (sim.accelerate_type == "const_q_mass") {
        spatial_virtual_grid::validate_bucket_capacity(
            sim.triangle_cell_hash, config,
            sim.threads_per_block_acc, sim.blocks_per_grid_acc,
            sim.max_threads_z, sim.max_threads_per_block,
            "Triangle cell mesh hash validation (acc const_q_mass)"
        );
    }

    const bool has_any_boundary = !sim.periodic_edge_node_list.empty() || !sim.rebounce_edge_node_list.empty();
    const double step_pad_ratio = has_any_boundary ? static_cast<double>(sim.boundary_padding_ratio) : 1.0;
    spatial_virtual_grid::validate_particle_step_size(
        sim.X, sim.V, sim.particle_number, sim.dimension, sim.dt,
        sim.triangle_cell_hash, config, sim.triangle_nodes, sim.node,
        static_cast<double>(sim.in_cell_eps), step_pad_ratio,
        "Initial particle CFL step validation"
    );
}

template void hash_table<double>(doggo_pipi<double>&, const spatial_virtual_grid::vGridConfig<double>&);
template void hash_table<float>(doggo_pipi<float>&, const spatial_virtual_grid::vGridConfig<float>&);

} // namespace pic::geometry::check
