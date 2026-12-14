#include "csr_class.h"
#include "spatial_virtual_grid.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace spatial_virtual_grid {

inline double two_times_tri_area(
    double px, double py,
    double x1, double y1,
    double x2, double y2
) noexcept {
    return std::abs((px - x1) * (py - y2) - (py - y1) * (px - x2));
}

template <typename T1>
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
    double in_cell_eps,
    double padding_ratio,
    const std::string& message
) {
    if (!(dt > T1(0)) || !std::isfinite(dt)) {
        throw std::runtime_error("CFL Validation Error: sim.dt must be finite and > 0.");
    }
    if (triangle_nodes.empty() || particle_number == 0) {
        return;
    }
    if (dimension < 2) {
        throw std::runtime_error("CFL Validation Error: dimension must be >= 2.");
    }

    const size_t required_vec_len = particle_number * static_cast<size_t>(dimension);
    if (X.size() < required_vec_len || V.size() < required_vec_len) {
        throw std::runtime_error("CFL Validation Error: X or V size is smaller than particle_number * dimension.");
    }

    const size_t cell_N = triangle_nodes.size() / 3;
    std::vector<double> cell_two_area(cell_N, 0.0);
    std::vector<double> cell_min_edge(cell_N, 0.0);

    for (size_t c = 0; c < cell_N; ++c) {
        const size_t n0 = triangle_nodes[c * 3];
        const size_t n1 = triangle_nodes[c * 3 + 1];
        const size_t n2 = triangle_nodes[c * 3 + 2];

        const double x0 = static_cast<double>(nodes[n0 * dimension]);
        const double y0 = static_cast<double>(nodes[n0 * dimension + 1]);
        const double x1 = static_cast<double>(nodes[n1 * dimension]);
        const double y1 = static_cast<double>(nodes[n1 * dimension + 1]);
        const double x2 = static_cast<double>(nodes[n2 * dimension]);
        const double y2 = static_cast<double>(nodes[n2 * dimension + 1]);

        const double two_area = two_times_tri_area(x0, y0, x1, y1, x2, y2);
        const double l01 = std::hypot(x1 - x0, y1 - y0);
        const double l12 = std::hypot(x2 - x1, y2 - y1);
        const double l20 = std::hypot(x0 - x2, y0 - y2);
        const double min_e = std::min({l01, l12, l20});

        if (!(two_area > 0.0) || !(min_e > 0.0) || !std::isfinite(two_area) || !std::isfinite(min_e)) {
            throw std::runtime_error("Mesh Validation Error: degenerate or zero-area triangle at cell #" + std::to_string(c));
        }

        cell_two_area[c] = two_area;
        cell_min_edge[c] = min_e;
    }

    const double eff_ratio = (padding_ratio > 0.0) ? std::min(1.0, padding_ratio) : 1.0;
    const double eps = (in_cell_eps > 0.0) ? in_cell_eps : 1.0e-6;

    double peak_ratio    = 0.0;
    double peak_step     = 0.0;
    double peak_limit    = 0.0;
    size_t peak_particle = 0;
    size_t peak_cell     = 0;

    for (size_t p = 0; p < particle_number; ++p) {
        const size_t offset = p * static_cast<size_t>(dimension);
        const T1 raw_px = X[offset];
        const T1 raw_py = X[offset + 1];
        const double px = static_cast<double>(raw_px);
        const double py = static_cast<double>(raw_py);
        const double vx = static_cast<double>(V[offset]);
        const double vy = static_cast<double>(V[offset + 1]);

        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(vx) || !std::isfinite(vy)) {
            throw std::runtime_error("CFL Validation Error: non-finite X or V at particle #" + std::to_string(p));
        }

        const size_t bucket = compute_grid_index(raw_px, raw_py, config);
        if (bucket + 1 >= triangle_cell_hash.index.size()) {
            throw std::runtime_error("CFL Validation Error: bucket index out of bounds for particle #" + std::to_string(p));
        }

        bool found_cell = false;
        double local_min_edge = std::numeric_limits<double>::infinity();
        size_t matched_cell = 0;

        const size_t start_k = triangle_cell_hash.index[bucket];
        const size_t end_k   = triangle_cell_hash.index[bucket + 1];

        for (size_t k = start_k; k < end_k; ++k) {
            const size_t cell_id = triangle_cell_hash.table[k];
            const size_t n0 = triangle_nodes[cell_id * 3];
            const size_t n1 = triangle_nodes[cell_id * 3 + 1];
            const size_t n2 = triangle_nodes[cell_id * 3 + 2];

            const double x0 = static_cast<double>(nodes[n0 * dimension]);
            const double y0 = static_cast<double>(nodes[n0 * dimension + 1]);
            const double x1 = static_cast<double>(nodes[n1 * dimension]);
            const double y1 = static_cast<double>(nodes[n1 * dimension + 1]);
            const double x2 = static_cast<double>(nodes[n2 * dimension]);
            const double y2 = static_cast<double>(nodes[n2 * dimension + 1]);

            const double a0  = two_times_tri_area(px, py, x1, y1, x2, y2);
            const double a1  = two_times_tri_area(px, py, x2, y2, x0, y0);
            const double a2  = two_times_tri_area(px, py, x0, y0, x1, y1);
            const double ABC = cell_two_area[cell_id];

            const double dA_norm = std::abs(ABC - (a0 + a1 + a2)) / ABC;
            if (dA_norm < eps) {
                if (!found_cell || cell_min_edge[cell_id] < local_min_edge) {
                    local_min_edge = cell_min_edge[cell_id];
                    matched_cell   = cell_id;
                }
                found_cell = true;
            }
        }

        if (!found_cell) {
            throw std::runtime_error(
                "CFL Validation Error: initial particle #" + std::to_string(p) +
                " at (" + std::to_string(px) + ", " + std::to_string(py) + ") lies outside all mesh triangles."
            );
        }

        const double step_p  = std::hypot(vx, vy) * static_cast<double>(dt);
        const double limit_p = eff_ratio * local_min_edge;
        const double ratio_p = step_p / limit_p;

        if (step_p >= limit_p) {
            throw std::runtime_error(
                "CFL Validation Error: particle #" + std::to_string(p) +
                " step (|V|*dt = " + std::to_string(step_p) +
                ") exceeds local triangle min-edge limit (" + std::to_string(limit_p) + ")."
            );
        }

        if (ratio_p >= peak_ratio) {
            peak_ratio    = ratio_p;
            peak_step     = step_p;
            peak_limit    = limit_p;
            peak_particle = p;
            peak_cell     = matched_cell;
        }
    }

    const char* title = message.empty() ? "Particle step validation" : message.c_str();
    std::printf(
        "[Pass] %s\n"
        "       Local CFL check  : %zu particles\n"
        "       Peak step/limit  : %.2f%% (particle #%zu in tri #%zu)\n"
        "       Step vs. limit   : %.4e < %.4e (local min edge)\n"
        "------------------------------------------------------------------------------\n",
        title,
        particle_number,
        peak_ratio * 100.0, peak_particle, peak_cell,
        peak_step, peak_limit
    );
}

template void validate_particle_step_size<float>(
    const std::vector<float>&, const std::vector<float>&, size_t, uint32_t, float,
    const csr_hash_class&, const vGridConfig<float>&, const std::vector<size_t>&, const std::vector<float>&,
    double, double, const std::string&
);
template void validate_particle_step_size<double>(
    const std::vector<double>&, const std::vector<double>&, size_t, uint32_t, double,
    const csr_hash_class&, const vGridConfig<double>&, const std::vector<size_t>&, const std::vector<double>&,
    double, double, const std::string&
);

} // namespace spatial_virtual_grid
