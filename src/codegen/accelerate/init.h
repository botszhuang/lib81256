#ifndef CODEGEN_ACCELERATE_INIT_H
#define CODEGEN_ACCELERATE_INIT_H

#include <array>
#include <variant>
#include <utility>

#include "const_q_mass.h"
#include "leapfrog/init.h"

namespace accelerate {

    class acc {
        using ConstQMass = codegen::accelerate::const_q_mass::acc;
        using LeapfrogA  = codegen::leapfrog::A::acc;

        std::variant<ConstQMass, LeapfrogA> active;

        template <typename T>
        explicit acc(std::in_place_type_t<T> tag, auto&&... params)
            : active(tag, std::forward<decltype(params)>(params)...) {}

    public:
        // Field-to-Particle 插值加速度：A = (q / m) * E(cell_of(X))
        template <typename ArrA, typename ArrX, typename ArrE>
        static acc make_const_q_mass_acc(
            CUmodule m,
            ArrA& A,
            ArrX& X,
            ArrE& cell_E,
            CUdeviceptr& q_m,
            CUdeviceptr& d_csr_index,
            CUdeviceptr& d_csr_table,
            CUdeviceptr& d_cells,
            CUdeviceptr& d_nodes,
            const std::array<unsigned int, 3>& blocks,
            const std::array<unsigned int, 3>& threads,
            unsigned int steps
        ) {
            return acc(
                std::in_place_type<ConstQMass>,
                m, A, X, cell_E, q_m,
                d_csr_index, d_csr_table, d_cells, d_nodes,
                blocks, threads, steps
            );
        }

        // 預設 Leapfrog A(X)
        template <typename ArrA, typename ArrX>
        static acc make_leapfrog_acc(
            CUmodule m,
            const ArrA& A,
            const ArrX& X,
            const std::array<unsigned int, 3>& blocks,
            const std::array<unsigned int, 3>& threads,
            unsigned int steps
        ) {
            return acc(std::in_place_type<LeapfrogA>, m, A, X, blocks, threads, steps);
        }

        [[nodiscard]] CUfunction func() const noexcept {
            return std::visit([](const auto& x) -> CUfunction { return x.fn; }, active);
        }

        [[nodiscard]] void** args(unsigned int s = 0) noexcept {
            return std::visit([s](auto& x) -> void** { return x.args[s].args; }, active);
        }

        [[nodiscard]] const std::array<unsigned int, 3>& blocks() const noexcept {
            return std::visit([](const auto& x) -> const std::array<unsigned int, 3>& { return x.blocks; }, active);
        }

        [[nodiscard]] const std::array<unsigned int, 3>& threads() const noexcept {
            return std::visit([](const auto& x) -> const std::array<unsigned int, 3>& { return x.threads; }, active);
        }
    };

} // namespace accelerate

#endif // CODEGEN_ACCELERATE_INIT_H
