#ifndef CODEGEN_SUBTRACT_Q0_INIT_H
#define CODEGEN_SUBTRACT_Q0_INIT_H

#include "api/api.h"
#include "toolkit/toolkit.h"
#include "loop/loop.h"

namespace codegen::subtract_Q0 {

    enum ArgOrder {
            Q = 0,
            Q_0,
            TOTAL
        };

        struct func : public codegen::DynamicFunc {
            explicit func(CUmodule m = nullptr, bool enable = true)
                : codegen::DynamicFunc("subtract_Q0", m, enable) {}

            explicit func(std::string custom_name, CUmodule m = nullptr, bool enable = true)
                : codegen::DynamicFunc(std::move(custom_name), m, enable) {}
        };

        struct arg {
            void * args[static_cast<std::size_t>(ArgOrder::TOTAL)]{};

            void setQ(const auto& Q, const auto& Q0, const func& f) noexcept {
                if (!f.enable()) return;
                args[static_cast<std::size_t>(ArgOrder::Q)]   = (void*)&Q;
                args[static_cast<std::size_t>(ArgOrder::Q_0)] = (void*)&Q0;
            }
        };

        template <typename T1> struct var {
            llvm::Module &m;
            mySize_t node_N;
            llvm::Type * doubleTy;
            std::array<myUint, 3> threads_per_block;
            std::array<myUint, 3> blocks_per_grid;
            myUint unroll_N;
            std::string func_name;
        };

        template <typename T1> void codegen(var<T1> &vx);
  
} // namespace codegen::subtract_Q0

#endif // CODEGEN_SUBTRACT_Q0_INIT_H
