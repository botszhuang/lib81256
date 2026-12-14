#ifndef CODEGEN_ACCELERATE_INIT_H
#define CODEGEN_ACCELERATE_INIT_H

#include <array>
#include <variant>
#include <utility>

#include "const_q_mass.h"
#include "leapfrog/init.h"

namespace accelerate {

    class acc {
    public:
        using ConstQMass = codegen::accelerate::const_q_mass::acc;
        using LeapfrogA  = codegen::leapfrog::A::acc;

    private:
        std::variant<std::monostate, ConstQMass, LeapfrogA> active;

        template <typename T>
        explicit acc(std::in_place_type_t<T> tag, auto&&... params)
            : active(tag, std::forward<decltype(params)>(params)...) {}

    public:
        acc() = default;

        void init_const_q_mass_func(
            CUmodule m,
            const std::array<unsigned int, 3>& blocks,
            const std::array<unsigned int, 3>& threads
        ) {
            active.emplace<ConstQMass>(
                codegen::accelerate::const_q_mass::func(m, true),
                std::vector<codegen::accelerate::const_q_mass::arg>{},
                blocks,
                threads
            );
        }

        void init_leapfrog_func(
            CUmodule m,
            const std::array<unsigned int, 3>& blocks,
            const std::array<unsigned int, 3>& threads
        ) {
            active.emplace<LeapfrogA>(
                codegen::leapfrog::A::func(m, true),
                std::vector<codegen::leapfrog::A::arg>{},
                blocks,
                threads
            );
        }

        template <typename ArrA, typename ArrX, typename ArrE>
        void set_const_q_mass_args(
            ArrA& A,
            ArrX& X,
            ArrE& cell_E,
            CUdeviceptr& q_m,
            CUdeviceptr& d_csr_index,
            CUdeviceptr& d_csr_table,
            CUdeviceptr& d_cells,
            CUdeviceptr& d_nodes,
            unsigned int steps
        ) {
            auto& c = std::get<ConstQMass>(active);
            c.args.resize(steps);
            codegen::accelerate::const_q_mass::set_multi_buffers(
                c.args.data(), A, X, cell_E, q_m,
                d_csr_index, d_csr_table, d_cells, d_nodes,
                steps, c.fn
            );
        }

        template <typename ArrA, typename ArrX>
        void set_leapfrog_args(
            const ArrA& A,
            const ArrX& X,
            unsigned int steps
        ) {
            auto& l = std::get<LeapfrogA>(active);
            l.args.resize(steps);
            codegen::leapfrog::A::set_multi_buffers(l.args.data(), A, X, steps, l.fn);
        }

        void clear_args() noexcept {
            std::visit([](auto& x) {
                if constexpr (!std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                    for (auto& elem : x.args) { elem = {}; }
                    x.args.clear();
                }
            }, active);
        }

        void reset_func() noexcept {
            active.emplace<std::monostate>();
        }

        [[nodiscard]] bool valid() const noexcept {
            return !std::holds_alternative<std::monostate>(active);
        }

        [[nodiscard]] CUfunction func() const noexcept {
            return std::visit([](const auto& x) -> CUfunction {
                if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                    return nullptr;
                } else {
                    return x.fn;
                }
            }, active);
        }

        [[nodiscard]] void** args(unsigned int s = 0) noexcept {
            return std::visit([s](auto& x) -> void** {
                if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                    return nullptr;
                } else {
                    return x.args[s].args;
                }
            }, active);
        }

        [[nodiscard]] const std::array<unsigned int, 3>& blocks() const noexcept {
            static constexpr std::array<unsigned int, 3> dummy{1, 1, 1};
            return std::visit([](const auto& x) -> const std::array<unsigned int, 3>& {
                if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                    return dummy;
                } else {
                    return x.blocks;
                }
            }, active);
        }

        [[nodiscard]] const std::array<unsigned int, 3>& threads() const noexcept {
            static constexpr std::array<unsigned int, 3> dummy{1, 1, 1};
            return std::visit([](const auto& x) -> const std::array<unsigned int, 3>& {
                if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                    return dummy;
                } else {
                    return x.threads;
                }
            }, active);
        }
    };

} // namespace accelerate

#endif // CODEGEN_ACCELERATE_INIT_H
