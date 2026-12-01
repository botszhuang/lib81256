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
        nv_metadata(
            m,
            funcName,
            static_cast<unsigned int>(threads_per_block[0]),
            static_cast<unsigned int>(threads_per_block[1]),
            static_cast<unsigned int>(threads_per_block[2])
        );
    }
}
#endif
