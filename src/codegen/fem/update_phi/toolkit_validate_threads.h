#ifndef CODEGEN_FEM_UPDATE_PHI_TOOLKIT_VALIDATE_THREADS_H
#define CODEGEN_FEM_UPDATE_PHI_TOOLKIT_VALIDATE_THREADS_H

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace codegen::fem::jacobi::update_phi::detail {

inline uint32_t validate_power_of_two_threads(
    const std::array<unsigned int, 3> &threads_per_block,
    std::array<uint32_t, 3> &tpb_out
) {
    tpb_out = {
        static_cast<uint32_t>(threads_per_block[0]),
        static_cast<uint32_t>(threads_per_block[1]),
        static_cast<uint32_t>(threads_per_block[2])
    };
    const uint32_t total = tpb_out[0] * tpb_out[1] * tpb_out[2];
    if (total == 0 || (total & (total - 1)) != 0) {
        throw std::runtime_error(
            "FEM Jacobi Codegen Error: threads_per_block total count (" +
            std::to_string(total) + ") must be a non-zero power of 2."
        );
    }
    return total;
}

} // namespace codegen::fem::jacobi::update_phi::detail

#endif // CODEGEN_FEM_UPDATE_PHI_TOOLKIT_VALIDATE_THREADS_H
