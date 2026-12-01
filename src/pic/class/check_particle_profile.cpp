#include "class.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

template <typename T1>
void Pic<T1>::check_particle_profile() {
    if (particle_number == 0 && loop_N != 1) {
        throw std::runtime_error(
            "Input Error: zero-particle mode (sim.particle_number == 0) requires sim.loop_N == 1."
        );
    }
    if (particle_number > 0 && loop_N == 0) {
        throw std::runtime_error(
            "Input Error: sim.loop_N must be > 0 when sim.particle_number > 0."
        );
    }

    const size_t expected_vec_size = particle_number * static_cast<size_t>(dimension);
    if (X.size() != expected_vec_size) {
        throw std::runtime_error(
            "Input Error: sim.X.size() (" + std::to_string(X.size()) +
            ") must equal particle_number * dimension (" + std::to_string(expected_vec_size) + ")."
        );
    }
    if (V.size() != expected_vec_size) {
        throw std::runtime_error(
            "Input Error: sim.V.size() (" + std::to_string(V.size()) +
            ") must equal particle_number * dimension (" + std::to_string(expected_vec_size) + ")."
        );
    }
    if (A.empty()) {
        A.assign(expected_vec_size, static_cast<T1>(0));
    } else if (A.size() != expected_vec_size) {
        throw std::runtime_error(
            "Input Error: sim.A.size() (" + std::to_string(A.size()) +
            ") must equal particle_number * dimension (" + std::to_string(expected_vec_size) + ")."
        );
    }
    for (size_t i = 0; i < A.size(); ++i) {
        if (!std::isfinite(A[i])) {
            throw std::runtime_error("Input Error: non-finite particle acceleration in sim.A at index " + std::to_string(i) + ".");
        }
    }

    if (!accelerate_type.empty() && accelerate_type != "const_q_mass") {
        throw std::runtime_error("Input Error: unsupported sim.accelerate_type '" + accelerate_type + "'.");
    }

    if (accelerate_type == "const_q_mass") {
        if (charge.size() != particle_number || mass.size() != particle_number) {
            throw std::runtime_error(
                "Input Error: const_q_mass requires sim.charge.size() and sim.mass.size() to equal particle_number (" +
                std::to_string(particle_number) + ")."
            );
        }
    } else {
        if (charge.empty()) {
            charge.assign(particle_number, static_cast<T1>(0));
        } else if (charge.size() != particle_number) {
            throw std::runtime_error(
                "Input Error: sim.charge.size() (" + std::to_string(charge.size()) +
                ") must equal particle_number (" + std::to_string(particle_number) + ")."
            );
        }

        if (mass.empty()) {
            mass.assign(particle_number, static_cast<T1>(1));
        } else if (mass.size() != particle_number) {
            throw std::runtime_error(
                "Input Error: sim.mass.size() (" + std::to_string(mass.size()) +
                ") must equal particle_number (" + std::to_string(particle_number) + ")."
            );
        }
    }

    q_m.assign(particle_number, static_cast<T1>(0));
    for (size_t i = 0; i < particle_number; ++i) {
        if (!std::isfinite(charge[i])) {
            throw std::runtime_error("Input Error: non-finite particle charge at index " + std::to_string(i) + ".");
        }
        if (!(std::abs(mass[i]) > T1(0)) || !std::isfinite(mass[i])) {
            throw std::runtime_error("Input Error: zero or non-finite particle mass at index " + std::to_string(i) + ".");
        }
        q_m[i] = charge[i] / mass[i];
    }
}

template void Pic<double>::check_particle_profile();
template void Pic<float>::check_particle_profile();
