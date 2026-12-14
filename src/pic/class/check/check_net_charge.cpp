#include "check.h"
#include "check_helper.h"
#include "class.h"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace pic::check {

template <typename T1>
void net_charge(const doggo_pipi<T1>& sim) {
    if (sim.fixed_node_number != 0 || sim.has_background_Q0 || sim.triangle_nodes.empty() || sim.charge.empty()) {
        return;
    }

    double total_charge = 0.0;
    double sum_abs_charge = 0.0;
    const std::size_t n_q = std::min(sim.particle_number, sim.charge.size());
    for (std::size_t i = 0; i < n_q; ++i) {
        const double q_i = static_cast<double>(sim.charge[i]);
        total_charge += q_i;
        sum_abs_charge += std::abs(q_i);
    }

    expect(
        !(sum_abs_charge > 0.0 && std::abs(total_charge) > 1.0e-9 * sum_abs_charge),
        "Boundary Setup Error: fixed_boudary_node_list is empty (pure Periodic/Neumann BC), "
        "but net particle charge ({:.6e}) != 0. By Gauss's Law, Poisson equation has no solution "
        "and Jacobi phi will diverge. Please fix at least one boundary node potential or use a charge-neutral plasma.",
        total_charge
    );
}

template void net_charge<double>(const doggo_pipi<double>&);
template void net_charge<float>(const doggo_pipi<float>&);

} // namespace pic::check
