#pragma once

#ifdef CASTXML_BYPASS
namespace pybind11 {
    template <typename T, int ExtraFlags = 0> class array_t {};
}
#endif