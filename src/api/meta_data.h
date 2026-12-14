#ifndef API_META_DATA_H
#define API_META_DATA_H

#include <array>
#include <string>
#include "../nv/nv_helper.h"

namespace api {
    inline void gpu_meta_data(llvm::Module &m, const std::string &funcName) {
        nv_metadata(m, funcName);
    }

    template <typename T>
    inline void gpu_meta_data(
        llvm::Module &m,
        const std::string &funcName,
        const std::array<T, 3> &threads_per_block
    ) {
        // Pass 1 (gpu_mod_probe): 僅標記 .entry kernel，不寫死 .maxntid，
        // 讓 cuFuncGetAttribute(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK) 回報真實暫存器硬體上限
        if (m.getModuleIdentifier() == "gpu_mod_probe") {
            nv_metadata(m, funcName);
            return;
        }

        // Pass 2 (gpu_mod): 寫入特化後的精準 .maxntid tx, ty, tz
        nv_metadata(
            m,
            funcName,
            static_cast<unsigned int>(threads_per_block[0]),
            static_cast<unsigned int>(threads_per_block[1]),
            static_cast<unsigned int>(threads_per_block[2])
        );
    }
}
#endif // API_META_DATA_H
