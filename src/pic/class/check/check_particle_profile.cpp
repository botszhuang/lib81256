#include "check.h"
#include "check_helper.h"
#include "class.h"
#include <cmath>
#include <cstddef>

namespace pic::check {

template <typename T1>
void particle_profile(doggo_pipi<T1>& sim) {
    if (sim.particle_number == 0) {
        expect(
            sim.loop_N == 1,
            "Input Error: zero-particle mode (sim.particle_number == 0) requires sim.loop_N == 1."
        );
    } else {
        expect(
            sim.loop_N > 0,
            "Input Error: sim.loop_N must be > 0 when sim.particle_number > 0."
        );
    }

    const std::size_t expected_vec_size = sim.particle_number * static_cast<std::size_t>(sim.dimension);
    validate_size(sim.X, expected_vec_size, "X", "particle_number * dimension");
    validate_size(sim.V, expected_vec_size, "V", "particle_number * dimension");
    init_or_validate_size(sim.A, expected_vec_size, static_cast<T1>(0), "A", "particle_number * dimension");
    validate_all_finite(sim.A, "particle acceleration in sim.A");

    if (!sim.accelerate_type.empty()) {
        expect(
            sim.accelerate_type == "const_q_mass",
            "Input Error: unsupported sim.accelerate_type '{}'.",
            sim.accelerate_type
        );
    }

    if (sim.accelerate_type == "const_q_mass") {
        expect(
            sim.charge.size() == sim.particle_number && sim.mass.size() == sim.particle_number,
            "Input Error: const_q_mass requires sim.charge.size() and sim.mass.size() to equal particle_number ({}).",
            sim.particle_number
        );
    } else {
        init_or_validate_size(sim.charge, sim.particle_number, static_cast<T1>(0), "charge", "particle_number");
        init_or_validate_size(sim.mass, sim.particle_number, static_cast<T1>(1), "mass", "particle_number");
    }

    sim.q_m.assign(sim.particle_number, static_cast<T1>(0));
    for (std::size_t i = 0; i < sim.particle_number; ++i) {
        expect(std::isfinite(sim.charge[i]), "Input Error: non-finite particle charge at index {}.", i);
        expect(
            std::isfinite(sim.mass[i]) && (std::abs(sim.mass[i]) > T1(0)),
            "Input Error: zero or non-finite particle mass at index {}.", i
        );
        sim.q_m[i] = sim.charge[i] / sim.mass[i];
    }
}

template void particle_profile<double>(doggo_pipi<double>&);
template void particle_profile<float>(doggo_pipi<float>&);

} // namespace pic::check
