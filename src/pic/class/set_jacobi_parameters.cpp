#include "class.h"
#include "check/check_helper.h"
#include <cmath>
#include <type_traits>

template <typename T1>
void doggo_pipi<T1>::set_jacobi_parameters() {
    pic::check::expect(pic::check::is_positive_finite(in_cell_eps), "Input Error: sim.in_cell_eps must be finite and > 0.");
    pic::check::expect(
        pic::check::is_positive_finite(boundary_padding_ratio) &&
        pic::check::is_nonnegative_finite(virtual_box_padding_ratio),
        "Input Error: invalid boundary_padding_ratio or virtual_box_padding_ratio."
    );
    pic::check::expect(
        pic::check::is_nonnegative_finite(jacobi_max_res),
        "Input Error: sim.jacobi_max_res must be finite and >= 0."
    );
    pic::check::expect(
        std::isfinite(jacobi_omega) && (jacobi_omega > T1(0)) && (jacobi_omega <= T1(1)),
        "Input Error: sim.jacobi_omega must be finite and in (0, 1]."
    );
    pic::check::expect(
        max_jacobi_iter >= 0 && jacobi_check_interval >= 0,
        "Input Error: max_jacobi_iter and jacobi_check_interval must be >= 0."
    );

    if (jacobi_max_res == T1(0)) {
        jacobi_max_res = std::is_same_v<T1, float> ? static_cast<T1>(1.0e-4) : static_cast<T1>(1.0e-6);
    }
    if (max_jacobi_iter == 0) {
        max_jacobi_iter = 50000;
    }
    if (jacobi_check_interval == 0) {
        jacobi_check_interval = 5;
    }
}

template void doggo_pipi<double>::set_jacobi_parameters();
template void doggo_pipi<float>::set_jacobi_parameters();
