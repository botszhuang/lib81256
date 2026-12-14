#ifndef CODEGEN_TOOLKIT_TOOLKIT_H
#define CODEGEN_TOOLKIT_TOOLKIT_H

#include <cstddef>
#include "triangle.h"
#include "sum_3_vars.h"
#include "vector.h"
#include "read_particle.h"
#include "locker.h"
#include "element.h"
#include "func_and_name.h"
#include "select_type.h"
#include "match_type.h"

inline size_t get_total_threads(const auto &t, const auto &b) noexcept {
    return static_cast<size_t>(t[0]) * t[1] * t[2] * b[0] * b[1] * b[2];
}

#endif // CODEGEN_TOOLKIT_TOOLKIT_H
