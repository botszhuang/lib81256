#include "class.h"
#include <cmath>
#include <stdexcept>

template <typename T1>
void Pic<T1>::set_jacobi_parameters() {
    if (!(in_cell_eps > T1(0)) || !std::isfinite(in_cell_eps)) {
        throw std::runtime_error("Input Error: sim.in_cell_eps must be finite and > 0.");
    }
    if (!(boundary_padding_ratio > T1(0)) || !std::isfinite(boundary_padding_ratio) ||
        !(virtual_box_padding_ratio >= T1(0)) || !std::isfinite(virtual_box_padding_ratio)) {
        throw std::runtime_error("Input Error: invalid boundary_padding_ratio or virtual_box_padding_ratio.");
    }
    if (jacobi_rtol < T1(0) || jacobi_atol < T1(0) || !std::isfinite(jacobi_rtol) || !std::isfinite(jacobi_atol)) {
        throw std::runtime_error("Input Error: jacobi_rtol and jacobi_atol must be finite and >= 0.");
    }
    if (max_jacobi_iter < 0 || jacobi_check_interval < 0) {
        throw std::runtime_error("Input Error: max_jacobi_iter and jacobi_check_interval must be >= 0.");
    }
}

template void Pic<double>::set_jacobi_parameters();
template void Pic<float>::set_jacobi_parameters();
