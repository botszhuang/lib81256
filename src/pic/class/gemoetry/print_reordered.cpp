#include "pic_gemoetry.h"
#include "class.h"
#include "func.h"
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

void ensure_output_dir(const std::string& output_dir) {
    std::error_code dir_ec;
    std::filesystem::create_directories(output_dir, dir_ec);
    if (dir_ec) {
        throw std::runtime_error("Failed to create output directory '" + output_dir + "': " + dir_ec.message());
    }
}

template <typename T1, typename VecT>
void write_reordered_mesh(
    const doggo_pipi<T1>& sim,
    const VecT& flat_data,
    unsigned int elem_dim,
    const char* file_name,
    const char* item_label
) {
    if (elem_dim == 0 || flat_data.empty() || (flat_data.size() % elem_dim != 0)) {
        return;
    }

    ensure_output_dir(sim.output_dir);
    const std::string file_path = sim.output_dir + "/" + file_name;
    const std::size_t item_count = flat_data.size() / elem_dim;

    std::string err_out;
    if (!pic_func::print_to_file(flat_data.data(), file_path.c_str(), item_count, elem_dim, err_out)) {
        throw std::runtime_error(
            std::string("Failed to write reordered ") + item_label + " to '" + file_path + "': " + err_out
        );
    }

    std::printf("[Mesh Output] Saved %zu reordered %s to %s\n", item_count, item_label, file_path.c_str());
}

} // namespace

namespace pic::geometry::print {

template <typename T1>
void edges_reordered(const doggo_pipi<T1>& sim) {
    write_reordered_mesh(sim, sim.global_edge, 2u, "edges_reordered.txt", "edges");
}

template <typename T1>
void nodes_reordered(const doggo_pipi<T1>& sim) {
    write_reordered_mesh(sim, sim.node, sim.dimension, "nodes_reordered.txt", "nodes");
}

template <typename T1>
void triangles_reordered(const doggo_pipi<T1>& sim) {
    write_reordered_mesh(sim, sim.triangle_nodes, 3u, "triangles_reordered.txt", "triangles");
}

template <typename T1>
void reordered_mesh(const doggo_pipi<T1>& sim) {
    nodes_reordered(sim);
    triangles_reordered(sim);
    edges_reordered(sim);
}

template void edges_reordered<float>(const doggo_pipi<float>&);
template void edges_reordered<double>(const doggo_pipi<double>&);
template void nodes_reordered<float>(const doggo_pipi<float>&);
template void nodes_reordered<double>(const doggo_pipi<double>&);
template void triangles_reordered<float>(const doggo_pipi<float>&);
template void triangles_reordered<double>(const doggo_pipi<double>&);
template void reordered_mesh<float>(const doggo_pipi<float>&);
template void reordered_mesh<double>(const doggo_pipi<double>&);

} // namespace pic::geometry::print
