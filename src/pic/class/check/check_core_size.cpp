#include "check.h"
#include "check_helper.h"
#include "class.h"
#include <cctype>
#include <cstddef>
#include <string>

namespace {

bool is_valid_sm_version(const std::string& sm_version) noexcept {
    if (sm_version.size() <= 3 || sm_version.rfind("sm_", 0) != 0) {
        return false;
    }
    for (std::size_t i = 3; i < sm_version.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(sm_version[i]);
        const bool is_arch_suffix = (i + 1 == sm_version.size()) && (ch == 'a' || ch == 'f');
        if (!std::isdigit(ch) && !is_arch_suffix) {
            return false;
        }
    }
    return std::isdigit(static_cast<unsigned char>(sm_version[3])) != 0;
}

} // namespace

namespace pic::check {

template <typename T1>
void core_size(const doggo_pipi<T1>& sim) {
    expect(
        is_valid_sm_version(sim.SM_version),
        "Input Error: invalid sim.SM_version '{}' (expected format like 'sm_86').",
        sim.SM_version
    );
    expect(sim.print_interval > 0, "Input Error: sim.print_interval must be > 0.");
    expect(sim.dimension == 2, "Input Error: sim.dimension must be 2.");
    expect(is_positive_finite(sim.dt), "Input Error: sim.dt must be finite and > 0.");
    expect(!sim.output_dir.empty(), "Input Error: sim.output_dir cannot be empty.");

    const bool valid_warp = (sim.WARP_N > 0) && ((sim.WARP_N & (sim.WARP_N - 1)) == 0);
    const bool valid_tpb  = (sim.max_threads_per_block >= sim.WARP_N) && (sim.max_threads_per_block <= 1024);
    expect(valid_warp && valid_tpb, "Input Error: invalid WARP_N or max_threads_per_block.");
}

template void core_size<double>(const doggo_pipi<double>&);
template void core_size<float>(const doggo_pipi<float>&);

} // namespace pic::check
