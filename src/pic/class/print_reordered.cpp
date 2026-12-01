#include "class.h"
#include "func.h"
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace pic_func {

namespace {

inline std::string prepare_output_path(const std::string& file_name, const std::string& output_dir) {
    std::error_code dir_ec;
    std::filesystem::create_directories(output_dir, dir_ec);
    if (dir_ec) {
        throw std::runtime_error("Failed to create output directory '" + output_dir + "': " + dir_ec.message());
    }
    return output_dir + "/" + file_name;
}

} // namespace

template <typename T1>
void print_edges_reordered(const Pic<T1> &g0) {
    constexpr unsigned int dim = 2;
    if (g0.global_edge.empty() || g0.global_edge.size() % dim != 0) {
        return;
    }

    const std::string f_name = prepare_output_path("edges_reordered.txt", g0.output_dir);
    const size_t edge_count = g0.global_edge.size() / dim;

    std::string err_out;
    if (!print_to_file(g0.global_edge.data(), f_name.c_str(), edge_count, dim, err_out)) {
        throw std::runtime_error("Failed to write reordered edges to '" + f_name + "': " + err_out);
    }

    std::printf("[Mesh Output] Saved %zu reordered edges to %s\n", edge_count, f_name.c_str());
}

template <typename T1>
void print_nodes_reordered(const Pic<T1> &g0) {
    const unsigned int dim = g0.dimension;
    if (dim == 0 || g0.node.empty() || g0.node.size() % dim != 0) {
        return;
    }

    const std::string f_name = prepare_output_path("nodes_reordered.txt", g0.output_dir);
    const size_t node_count = g0.node.size() / dim;

    std::string err_out;
    if (!print_to_file(g0.node.data(), f_name.c_str(), node_count, dim, err_out)) {
        throw std::runtime_error("Failed to write reordered nodes to '" + f_name + "': " + err_out);
    }

    std::printf("[Mesh Output] Saved %zu reordered nodes to %s\n", node_count, f_name.c_str());
}

template <typename T1>
void print_triangles_reordered(const Pic<T1> &g0) {
    constexpr unsigned int dim = 3;
    if (g0.triangle_nodes.empty() || g0.triangle_nodes.size() % dim != 0) {
        return;
    }

    const std::string f_name = prepare_output_path("triangles_reordered.txt", g0.output_dir);
    const size_t tri_count = g0.triangle_nodes.size() / dim;

    std::string err_out;
    if (!print_to_file(g0.triangle_nodes.data(), f_name.c_str(), tri_count, dim, err_out)) {
        throw std::runtime_error("Failed to write reordered triangles to '" + f_name + "': " + err_out);
    }

    std::printf("[Mesh Output] Saved %zu reordered triangles to %s\n", tri_count, f_name.c_str());
}

template void print_edges_reordered(const Pic<float> &g0);
template void print_edges_reordered(const Pic<double> &g0);

template void print_nodes_reordered(const Pic<float> &g0);
template void print_nodes_reordered(const Pic<double> &g0);

template void print_triangles_reordered(const Pic<float> &g0);
template void print_triangles_reordered(const Pic<double> &g0);

} // namespace pic_func
