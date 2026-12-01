#ifndef CODEGEN_DEFINE_FUNCNAME_H
#define CODEGEN_DEFINE_FUNCNAME_H

#include <algorithm>
#include <cstdio>
#include "api/api.h"

namespace codegen {
    struct DynamicFunc {
        CUfunction func = nullptr;
        std::string funcName;
        bool is_enabled = true; // 儲存啟用狀態

        // Name the function upon creation; only query CUmodule if enable == true
        explicit DynamicFunc(std::string name, CUmodule m = nullptr, bool enable = true)
            : funcName(std::move(name) + "_func"), is_enabled(enable) {
            if (is_enabled && m != nullptr) {
                getFunc(m);
            }
        }

        // getFunc(m) using the stored name
        inline void getFunc(CUmodule m) {
            if (is_enabled && m != nullptr) {
                api::moduleGetFunction(&func, m, funcName.c_str());
            }
        }

        // Get the name when you need it
        [[nodiscard]] inline const std::string& name() const noexcept {
            return funcName;
        }

        // 供子類別與外部直接查詢是否啟用
        [[nodiscard]] constexpr bool enable() const noexcept {
            return is_enabled;
        }

        // 支援直接隱式或顯式轉型為 CUfunction，避免類別名稱與成員變數名稱衝突
        operator CUfunction() const noexcept {
            return func;
        }
    };
}
#endif // CODEGEN_DEFINE_FUNCNAME_H
