#pragma once

#ifdef CASTXML_BYPASS
namespace pybind11 {
    template <typename T> class array_t {};
}
#endif
