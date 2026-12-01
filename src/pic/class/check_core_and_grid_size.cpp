#include "class.h"
#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

inline bool is_valid_sm_version(const std::string& sm) noexcept {
    if (sm.size() <= 3 || sm.rfind("sm_", 0) != 0) {
        return false;
    }
    for (size_t i = 3; i < sm.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(sm[i]);
        const bool is_arch_suffix = (i + 1 == sm.size()) && (c == 'a' || c == 'f');
        if (!std::isdigit(c) && !is_arch_suffix) {
            return false;
        }
    }
    return std::isdigit(static_cast<unsigned char>(sm[3])) != 0;
}

} // namespace

template <typename T1>
void Pic<T1>::check_core_and_grid_size() {
    if (!is_valid_sm_version(SM_version)) {
        throw std::runtime_error(
            "Input Error: invalid sim.SM_version '" + SM_version + "' (expected format like 'sm_86')."
        );
    }
    if (print_interval == 0) {
        throw std::runtime_error("Input Error: sim.print_interval must be > 0.");
    }
    if (dimension != 2) {
        throw std::runtime_error("Input Error: sim.dimension must be 2.");
    }
    if (!(dt > T1(0)) || !std::isfinite(dt)) {
        throw std::runtime_error("Input Error: sim.dt must be finite and > 0.");
    }
    if (output_dir.empty()) {
        throw std::runtime_error("Input Error: sim.output_dir cannot be empty.");
    }
    if (WARP_N == 0 || (WARP_N & (WARP_N - 1)) != 0 || max_threads_per_block < WARP_N || max_threads_per_block > 1024) {
        throw std::runtime_error("Input Error: invalid WARP_N or max_threads_per_block.");
    }

    if (!virtual_grid_size.empty()) {
        if (virtual_grid_size.size() > 2) {
            throw std::runtime_error("Input Error: sim.virtual_grid_size cannot have more than 2 dimensions.");
        }
        const size_t gx = virtual_grid_size[0];
        const size_t gy = (virtual_grid_size.size() == 2) ? virtual_grid_size[1] : gx;
        constexpr size_t MAX_VIRTUAL_GRID_BUCKETS = 4194304ULL; // 2048 x 2048
        if (gx == 0 || gy == 0 || gx > MAX_VIRTUAL_GRID_BUCKETS / gy) {
            throw std::runtime_error(
                "Input Error: sim.virtual_grid_size [" + std::to_string(gx) + ", " + std::to_string(gy) +
                "] must be non-zero and total buckets <= " + std::to_string(MAX_VIRTUAL_GRID_BUCKETS) + "."
            );
        }
    }

    if (node_number == 0 || node.empty()) {
        throw std::runtime_error("Input Error: mesh nodes cannot be empty.");
    }
    const size_t expected_node_coords = node_number * static_cast<size_t>(dimension);
    if (node.size() != expected_node_coords) {
        throw std::runtime_error(
            "Input Error: sim.node.size() (" + std::to_string(node.size()) +
            ") must equal node_number * dimension (" + std::to_string(expected_node_coords) + ")."
        );
    }
    for (size_t i = 0; i < node.size(); ++i) {
        if (!std::isfinite(node[i])) {
            throw std::runtime_error("Input Error: non-finite coordinate in sim.node at index " + std::to_string(i) + ".");
        }
    }
    for (size_t i = 0; i < phi.size(); ++i) {
        if (!std::isfinite(phi[i])) {
            throw std::runtime_error("Input Error: non-finite potential in sim.phi at index " + std::to_string(i) + ".");
        }
    }
    if (triangle_nodes.empty()) {
        throw std::runtime_error("Input Error: sim.triangle_nodes cannot be empty.");
    }
    if (!global_edge.empty() && global_edge.size() % 2 != 0) {
        throw std::runtime_error("Input Error: sim.global_edge.size() must be a multiple of 2.");
    }
}

template void Pic<double>::check_core_and_grid_size();
template void Pic<float>::check_core_and_grid_size();
