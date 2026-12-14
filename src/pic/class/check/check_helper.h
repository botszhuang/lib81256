#ifndef PIC_CLASS_CHECK_CHECK_HELPER_H
#define PIC_CLASS_CHECK_CHECK_HELPER_H

#include <cmath>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace pic::check {

template <typename... Args>
[[noreturn]] inline void fail(std::format_string<Args...> fmt, Args&&... args) {
    throw std::runtime_error(std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void expect(bool cond, std::format_string<Args...> fmt, Args&&... args) {
    if (!cond) [[unlikely]] {
        fail(fmt, std::forward<Args>(args)...);
    }
}

template <typename ValueT>
[[nodiscard]] inline constexpr bool is_positive_finite(ValueT val) noexcept {
    return (val > ValueT(0)) && std::isfinite(val);
}

template <typename ValueT>
[[nodiscard]] inline constexpr bool is_nonnegative_finite(ValueT val) noexcept {
    return (val >= ValueT(0)) && std::isfinite(val);
}

template <typename VecT>
inline void validate_all_finite(
    const VecT& values,
    std::string_view label,
    std::string_view prefix = "Input Error"
) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        expect(std::isfinite(values[i]), "{}: non-finite {} at index {}.", prefix, label, i);
    }
}

template <typename VecT>
inline void validate_size(
    const VecT& values,
    std::size_t expected,
    std::string_view name,
    std::string_view expected_expr,
    std::string_view prefix = "Input Error"
) {
    expect(
        values.size() == expected,
        "{}: sim.{}.size() ({}) must equal {} ({}).",
        prefix, name, values.size(), expected_expr, expected
    );
}

template <typename ElemT>
inline void init_or_validate_size(
    std::vector<ElemT>& values,
    std::size_t expected,
    ElemT default_value,
    std::string_view name,
    std::string_view expected_expr,
    std::string_view prefix = "Input Error"
) {
    if (values.empty()) {
        values.assign(expected, default_value);
    } else {
        validate_size(values, expected, name, expected_expr, prefix);
    }
}

} // namespace pic::check

#endif // PIC_CLASS_CHECK_CHECK_HELPER_H
