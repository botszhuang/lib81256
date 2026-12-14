#ifndef CODEGEN_LEAPFROG_INIT_H
#define CODEGEN_LEAPFROG_INIT_H

#include "llvm_ir.h"
#include "api/api.h"
#include "toolkit/toolkit.h"
#include "loop/loop.h"

namespace codegen::leapfrog {

    namespace X {

        enum ArgOrder {
            X_OUT = 0,
            X_IN,
            V_IN,
            TOTAL
        };

        struct func : public codegen::DynamicFunc {
            explicit func(CUmodule m = nullptr, bool enable = true)
                : codegen::DynamicFunc("X", m, enable) {}

            explicit func(std::string custom_name, CUmodule m = nullptr, bool enable = true)
                : codegen::DynamicFunc(std::move(custom_name), m, enable) {}
        };

        struct V0_func : public func {
            explicit V0_func(CUmodule m = nullptr, bool enable = true)
                : func("V0", m, enable) {}
        };

        struct arg {
            void * args[static_cast<std::size_t>(ArgOrder::TOTAL)]{};

            void setX(const auto& X, const auto& X_next, const auto& V_next, const func& f) noexcept {
                if (!f.enable()) return;
                args[static_cast<std::size_t>(ArgOrder::X_OUT)] = (void*)&X;
                args[static_cast<std::size_t>(ArgOrder::X_IN)]  = (void*)&X_next;
                args[static_cast<std::size_t>(ArgOrder::V_IN)]  = (void*)&V_next;
            }

            void setV(const auto& V, const auto& V_next, const auto& A_next, const func& f) noexcept {
                setX(V, V_next, A_next, f);
            }
        };

        template <typename T1> struct var {
            llvm::Module &m;
            T1 dt;
            myUint veritice_dim;
            mySize_t particle_N;
            std::array<myUint, 3> threads_per_block;
            std::array<myUint, 3> blocks_per_grid;
            myUint unroll_N;
            std::string func_name;
        };

        template <typename T1> void codegen(var<T1> &vx);

    } // namespace X

    inline void set_multi_XV_buffers(
        X::arg * argsX,
        X::arg * argsV,
        const auto& X,
        const auto& V,
        const auto& A,
        const unsigned int bufferSize,
        const X::func& fX
    ) noexcept {
        if (!fX.enable()) return;

        for (unsigned int i = 0; i < bufferSize; ++i) {
            unsigned int j = (i + bufferSize - 1) % bufferSize;
            argsX[i].setX(X[i], X[j], V[j], fX);
            argsV[i].setV(V[i], V[j], A[i], fX);
        }
    }

    namespace A {

        enum ArgOrder {
            A_OUT = 0,
            X_IN,
            TOTAL
        };

        struct func : public codegen::DynamicFunc {
            explicit func(CUmodule m = nullptr, bool enable = true)
                : codegen::DynamicFunc("A", m, enable) {}
        };

        struct arg {
            void * args[static_cast<std::size_t>(ArgOrder::TOTAL)]{};

            void set(const auto& A, const auto& X, const func& f) noexcept {
                if (!f.enable()) return;
                args[static_cast<std::size_t>(ArgOrder::A_OUT)] = (void*)&A;
                args[static_cast<std::size_t>(ArgOrder::X_IN)]  = (void*)&X;
            }
        };

        inline void set_multi_buffers(
            arg * args,
            const auto& A,
            const auto& X,
            const unsigned int bufferSize,
            const func& f
        ) noexcept {
            if (!f.enable()) return;
            for (unsigned int i = 0; i < bufferSize; ++i) {
                args[i].set(A[i], X[i], f);
            }
        }

        template <typename T1> struct var {
            llvm::Module &m;
            T1 dt;
            myUint veritice_dim;
            mySize_t particle_N;
            std::array<myUint, 3> threads_per_block;
            std::array<myUint, 3> blocks_per_grid;
            myUint unroll_N;
            std::string func_name;
        };

        template <typename T1> void codegen(var<T1> &va);

        struct acc {
            func fn;
            std::vector<arg> args;
            std::array<unsigned int, 3> blocks;
            std::array<unsigned int, 3> threads;

            acc() = default;
            acc(
                func fn_in,
                std::vector<arg> args_in,
                const std::array<unsigned int, 3>& blocks_in,
                const std::array<unsigned int, 3>& threads_in
            )
                : fn(std::move(fn_in))
                , args(std::move(args_in))
                , blocks(blocks_in)
                , threads(threads_in) {}

            acc(
                CUmodule m,
                const auto& A,
                const auto& X,
                const std::array<unsigned int, 3>& blocks_in,
                const std::array<unsigned int, 3>& threads_in,
                unsigned int steps
            )
                : fn(m, true)
                , args(steps)
                , blocks(blocks_in)
                , threads(threads_in)
            {
                set_multi_buffers(args.data(), A, X, steps, fn);
            }
        };
    } // namespace A

} // namespace codegen::leapfrog

#endif // CODEGEN_LEAPFROG_INIT_H
