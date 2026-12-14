#ifndef API_SUGGESTED_THREAD_AND_BLOCK_N_H
#define API_SUGGESTED_THREAD_AND_BLOCK_N_H

// =============================================================================
// 檔案名稱 : src/api/suggested_thread_and_block_N.h
// 模組功能 : 手刻版 CUDA Kernel 最佳執行緒區塊大小 (Threads per Block) 與
//            網格區塊數量 (Blocks per Grid) 自動調優器 (Occupancy Calculator)
//
// 【三層式結構與函式分工設計】
//   1. 回傳資料結構 (Structs)：
//      - common_suggestion : 1D 與 2D 共用的 SM 駐留指標 (總執行緒數、駐留 Block/Warp 數、
//                            全卡滿載最小 Block 數、Occupancy %、實測 num_regs 與 static_smem_bytes)。
//      - suggestion_1D     : 包含 common_suggestion + 1D X 軸執行緒數 (t_x)。
//      - suggestion_2D     : 包含 common_suggestion + 2D X 軸粒子執行緒數 (t_x) + 固定 Z 軸桶寬 (t_z)。
//
//   2. 核心試算函式 (namespace detail)：
//      - common_thread_and_block_number : 底層通用四木板枚舉引擎。
//      - thread_and_block_number_1D     : 呼叫 common_thread_and_block_number (鎖定 Z=1)，回傳 suggestion_1D。
//      - thread_and_block_number_2D     : 呼叫 common_thread_and_block_number (鎖定 Z=t_z)，回傳 suggestion_2D。
//
//   3. 公開一鍵調優介面 (Public API)：
//      - threads_1d_per_block  : 呼叫 thread_and_block_number_1D，回傳 { {t_x, 1, 1},   {b_x, 1, 1} }。
//      - threads_xxz_per_block : 呼叫 thread_and_block_number_2D，回傳 { {t_x, 1, t_z}, {b_x, 1, 1} }。
// =============================================================================

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <numeric>
#include <string_view>
#include <utility>

#include "DeviceGetAttribute.h"
#include "FuncGetAttribute.h"
#include "type_macro.h"

namespace api::suggested {

    inline constexpr int round_up(int val, int gran) {
        return ((val + gran - 1) / gran) * gran;
    }

    inline constexpr std::size_t ceil_div(std::size_t total, std::size_t per_block) {
        return (per_block == 0 || total == 0) ? 0 : ((total + per_block - 1) / per_block);
    }

    struct input_SuggestBlockSizeResult_const_struct {
        int num_subpartitions = 4;
        int reg_alloc_gran    = 256;
        int smem_alloc_gran   = 128;
    };

    struct common_suggestion {
        int suggested_total_threads_per_block;
        int active_blocks_per_sm;
        int active_warps;
        int min_blocks_per_grid;
        double max_occupancy_pct;
        int num_regs;
        int static_smem_bytes;
    };

    struct suggestion_1D {
        common_suggestion common;
        unsigned int t_x;
    };

    struct suggestion_2D {
        common_suggestion common;
        unsigned int t_x;
        unsigned int t_z;
    };

    namespace detail {

        inline auto calculate_max_warps_by_regs(
            const input_SuggestBlockSizeResult_const_struct& c0,
            const int warp_size,
            CUdevice dev,
            int num_regs
        ) {
            const int max_regs_per_sm  = api::dev::attr::max_regs_per_sm(dev);
            const int max_warps_per_sm = api::dev::attr::max_warps_per_sm(dev);
            const int cc_major         = api::dev::attr::cc_major(dev);

            const int driver_smem_overhead = (cc_major >= 8) ? 1024 : 0;

            int max_warps_by_regs = max_warps_per_sm;
            if (num_regs > 0) {
                const int regs_per_warp     = round_up(num_regs * warp_size, c0.reg_alloc_gran);
                const int regs_per_subpart  = max_regs_per_sm / c0.num_subpartitions;
                const int warps_per_subpart = regs_per_subpart / regs_per_warp;
                max_warps_by_regs           = std::min(max_warps_per_sm, warps_per_subpart * c0.num_subpartitions);
            }

            return std::make_pair(max_warps_by_regs, driver_smem_overhead);
        }

        struct sm_hardware_limits {
            int sm_count;
            int warp_N;
            int max_warps_per_sm;
            int max_block_per_sm;
            int max_smem_per_sm;
            int max_warps_by_regs;
            int driver_smem_overhead;
            int smem_alloc_gran;
            int raw_smem_bytes;
            int max_dynamic_smem_bytes;
        };

        inline constexpr bool is_valid_candidate_tx(
            int thread_per_block,
            int safe_tz,
            bool require_power_of_two_x
        ) noexcept {
            const int cand_tx = thread_per_block / safe_tz;
            if (cand_tx <= 0) {
                return false;
            }
            if (require_power_of_two_x && !std::has_single_bit(static_cast<unsigned int>(cand_tx))) {
                return false;
            }
            return true;
        }

        inline std::pair<int, int> compute_smem_block_limit(
            int thread_per_block,
            const sm_hardware_limits& hw,
            const std::function<std::size_t(int)>& dynamic_smem_fn,
            const std::function<int(int)>& static_smem_fn
        ) {
            const int dyn_smem_bytes = static_cast<int>(dynamic_smem_fn(thread_per_block));
            if (dyn_smem_bytes > hw.max_dynamic_smem_bytes) {
                return std::make_pair(-1, 0);
            }

            const int cand_static_smem = static_smem_fn ? static_smem_fn(thread_per_block) : hw.raw_smem_bytes;

            int limit_by_smem = hw.max_block_per_sm;
            const int user_smem = cand_static_smem + dyn_smem_bytes;
            if (user_smem > 0 || hw.driver_smem_overhead > 0) {
                const int total_block_smem = round_up(user_smem, hw.smem_alloc_gran) + hw.driver_smem_overhead;
                if (total_block_smem > 0) {
                    limit_by_smem = hw.max_smem_per_sm / total_block_smem;
                }
            }

            return std::make_pair(limit_by_smem, cand_static_smem);
        }

        inline constexpr int compute_active_blocks_per_sm(
            int warps_per_block,
            int limit_by_smem,
            const sm_hardware_limits& hw
        ) noexcept {
            const int limit_by_blocks = hw.max_block_per_sm;
            const int limit_by_warps  = hw.max_warps_per_sm / warps_per_block;
            const int limit_by_regs   = hw.max_warps_by_regs / warps_per_block;

            return std::min({
                limit_by_blocks,
                limit_by_warps,
                limit_by_regs,
                limit_by_smem
            });
        }

        inline constexpr void try_update_best_suggestion(
            common_suggestion& best,
            int thread_per_block,
            int active_blocks,
            int warps_per_block,
            int cand_static_smem,
            bool prefer_larger_block_on_tie,
            const sm_hardware_limits& hw
        ) noexcept {
            if (active_blocks <= 0) {
                return;
            }

            const int active_warps = active_blocks * warps_per_block;
            const bool is_better   = prefer_larger_block_on_tie
                                         ? (active_warps >= best.active_warps)
                                         : (active_warps >  best.active_warps);

            if (is_better) {
                best.suggested_total_threads_per_block = thread_per_block;
                best.active_blocks_per_sm              = active_blocks;
                best.active_warps                      = active_warps;
                best.min_blocks_per_grid               = active_blocks * hw.sm_count;
                best.max_occupancy_pct                 = (100.0 * active_warps) / hw.max_warps_per_sm;
                best.static_smem_bytes                 = cand_static_smem;
            }
        }

        inline common_suggestion common_thread_and_block_number(
            CUfunction func,
            CUdevice dev,
            int unit_z,
            const input_SuggestBlockSizeResult_const_struct& in = {},
            std::function<std::size_t(int)> dynamic_smem_fn = [](int) -> std::size_t { return 0; },
            std::function<int(int)> static_smem_fn = nullptr,
            bool prefer_larger_block_on_tie = false,
            bool require_power_of_two_x = false,
            int max_tpb_limit = 0
        ) {
            const int warp_N   = api::dev::attr::warp_N(dev);
            const int num_regs = api::func::attr::num_regs(func);

            auto [max_warps_by_regs, driver_smem_overhead] =
                calculate_max_warps_by_regs(in, warp_N, dev, num_regs);

            const sm_hardware_limits hw{
                .sm_count               = api::dev::attr::sm_N(dev),
                .warp_N                 = warp_N,
                .max_warps_per_sm       = api::dev::attr::max_warps_per_sm(dev),
                .max_block_per_sm       = api::dev::attr::max_block_per_sm(dev),
                .max_smem_per_sm        = api::dev::attr::max_smem_per_sm(dev),
                .max_warps_by_regs      = max_warps_by_regs,
                .driver_smem_overhead   = driver_smem_overhead,
                .smem_alloc_gran        = in.smem_alloc_gran,
                .raw_smem_bytes         = api::func::attr::static_smem_bytes(func),
                .max_dynamic_smem_bytes = api::func::attr::max_dynamic_smem_bytes(func)
            };

            const int safe_tz = std::max(1, unit_z);
            int max_threads_per_block = api::func::attr::max_threads_per_block(func);
            if (max_tpb_limit > 0) {
                const int floor_tpb = std::max(hw.warp_N, safe_tz);
                max_threads_per_block = std::min(max_threads_per_block, std::max(max_tpb_limit, floor_tpb));
            }

            const int lcm_step = std::lcm(hw.warp_N, safe_tz);
            const int tpb_step = (lcm_step <= max_threads_per_block) ? lcm_step : safe_tz;
            const int init_tpb = std::min(tpb_step, max_threads_per_block);

            common_suggestion best{
                .suggested_total_threads_per_block = init_tpb,
                .active_blocks_per_sm              = 1,
                .active_warps                      = -1,
                .min_blocks_per_grid               = hw.sm_count,
                .max_occupancy_pct                 = 0.0,
                .num_regs                          = num_regs,
                .static_smem_bytes                 = static_smem_fn ? static_smem_fn(init_tpb) : hw.raw_smem_bytes
            };

            for (int thread_per_block = tpb_step; thread_per_block <= max_threads_per_block; thread_per_block += tpb_step) {
                if (!is_valid_candidate_tx(thread_per_block, safe_tz, require_power_of_two_x)) {
                    continue;
                }

                const auto [limit_by_smem, cand_static_smem] =
                    compute_smem_block_limit(thread_per_block, hw, dynamic_smem_fn, static_smem_fn);
                if (limit_by_smem <= 0) {
                    continue;
                }

                const int warps_per_block = (thread_per_block + hw.warp_N - 1) / hw.warp_N;
                const int active_blocks   = compute_active_blocks_per_sm(warps_per_block, limit_by_smem, hw);

                try_update_best_suggestion(
                    best, thread_per_block, active_blocks, warps_per_block,
                    cand_static_smem, prefer_larger_block_on_tie, hw
                );
            }

            if (best.active_warps < 0) {
                best.active_warps = 1;
            }
            return best;
        }

        inline suggestion_1D thread_and_block_number_1D(
            CUfunction func,
            CUdevice dev,
            const input_SuggestBlockSizeResult_const_struct& in = {},
            std::function<std::size_t(int)> dynamic_smem_fn = [](int) -> std::size_t { return 0; },
            bool prefer_larger_block_on_tie = false,
            bool require_power_of_two = false,
            int max_tpb_limit = 0,
            std::size_t smem_bytes_per_tx = 0
        ) {
            std::function<int(int)> static_smem_fn = nullptr;
            if (smem_bytes_per_tx > 0) {
                static_smem_fn = [smem_bytes_per_tx](int total_tpb) -> int {
                    const std::size_t cand_tx = std::max<std::size_t>(1, static_cast<std::size_t>(total_tpb));
                    return static_cast<int>(cand_tx * smem_bytes_per_tx);
                };
            }

            const common_suggestion c = common_thread_and_block_number(
                func,
                dev,
                /*unit_z=*/1,
                in,
                std::move(dynamic_smem_fn),
                std::move(static_smem_fn),
                prefer_larger_block_on_tie,
                require_power_of_two,
                max_tpb_limit
            );

            return suggestion_1D{
                .common = c,
                .t_x    = static_cast<unsigned int>(std::max(1, c.suggested_total_threads_per_block))
            };
        }

        inline suggestion_2D thread_and_block_number_2D(
            unsigned int fixed_t_z,
            CUfunction func,
            CUdevice dev,
            const input_SuggestBlockSizeResult_const_struct& in = {},
            std::function<std::size_t(int)> dynamic_smem_fn = [](int) -> std::size_t { return 0; },
            bool prefer_larger_block_on_tie = false,
            bool require_power_of_two_x = false,
            int max_tpb_limit = 0,
            std::size_t smem_bytes_per_tx = 0
        ) {
            const int hw_max_tz    = api::dev::attr::Get(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev);
            const unsigned int t_z = std::clamp(fixed_t_z, 1u, static_cast<unsigned int>(hw_max_tz));

            std::function<int(int)> static_smem_fn = nullptr;
            if (smem_bytes_per_tx > 0) {
                static_smem_fn = [t_z, smem_bytes_per_tx](int total_tpb) -> int {
                    const std::size_t cand_tx = std::max<std::size_t>(1, static_cast<std::size_t>(total_tpb) / t_z);
                    return static_cast<int>(cand_tx * smem_bytes_per_tx);
                };
            }

            const common_suggestion c = common_thread_and_block_number(
                func,
                dev,
                static_cast<int>(t_z),
                in,
                std::move(dynamic_smem_fn),
                std::move(static_smem_fn),
                prefer_larger_block_on_tie,
                require_power_of_two_x,
                max_tpb_limit
            );

            const unsigned int t_x = std::max(
                1u,
                static_cast<unsigned int>(c.suggested_total_threads_per_block) / t_z
            );

            return suggestion_2D{
                .common = c,
                .t_x    = t_x,
                .t_z    = t_z
            };
        }

        inline std::pair<unsigned int, unsigned int> resolve_grid_x_for_total_N(
            std::size_t total_N,
            unsigned int suggested_tx,
            int min_blocks_per_grid,
            CUdevice dev,
            bool use_grid_stride_loop,
            bool require_power_of_two_x
        ) {
            unsigned int t_x = std::max(1u, suggested_tx);

            const std::size_t b_x_ref = ceil_div(total_N, t_x);

            const auto max_bx_per_grid_limit = api::dev::attr::max_block_x_per_grid(dev);
            const std::size_t max_bx         = static_cast<std::size_t>(max_bx_per_grid_limit);
            unsigned int b_x                 = static_cast<unsigned int>(std::min(b_x_ref, max_bx));

            if (static_cast<std::size_t>(t_x) > total_N) {
                if (require_power_of_two_x) {
                    const unsigned int pow2_n = std::bit_ceil(static_cast<unsigned int>(total_N));
                    t_x = std::min(t_x, std::max(1u, pow2_n));
                } else {
                    t_x = static_cast<unsigned int>(total_N);
                }
                b_x = 1u;
            } else if (use_grid_stride_loop && (min_blocks_per_grid > 0)) {
                const auto min_blocks = static_cast<unsigned int>(min_blocks_per_grid);
                b_x = std::clamp(b_x, 1u, min_blocks);
            }

            return std::make_pair(t_x, b_x);
        }

    } // namespace detail

    inline void print_launch_config(
        const common_suggestion& c,
        threadTy t_per_block,
        threadTy b_per_grid,
        const input_SuggestBlockSizeResult_const_struct& in = {},
        std::size_t dynamic_smem_bytes = 0,
        std::string_view kernel_name = "",
        std::FILE* out = stdout
    ) {
        std::fprintf(
            out,
            "[Probe Autotune]%s%.*s\n"
            "  Registers / Thread   : %d\n"
            "  Shared Mem / Block   : %zu B (static: %d B, dynamic: %zu B)\n"
            "  Suggested Threads/Blk: %d\n"
            "  Threads per Block    : (%u, %u, %u)\n"
            "  Blocks per Grid      : (%u, %u, %u)  [Full-GPU Min Blocks: %d]\n"
            "  Arch Granularity     : %d subparts | reg_gran: %d | smem_gran: %d B\n"
            "  Active per SM        : %d blocks (%d warps)\n"
            "  Max Occupancy        : %.1f%%\n",
            kernel_name.empty() ? "" : " ",
            static_cast<int>(kernel_name.size()), kernel_name.data(),
            c.num_regs,
            static_cast<std::size_t>(c.static_smem_bytes) + dynamic_smem_bytes,
            c.static_smem_bytes, dynamic_smem_bytes,
            c.suggested_total_threads_per_block,
            t_per_block[0], t_per_block[1], t_per_block[2],
            b_per_grid[0],  b_per_grid[1],  b_per_grid[2],  c.min_blocks_per_grid,
            in.num_subpartitions, in.reg_alloc_gran, in.smem_alloc_gran,
            c.active_blocks_per_sm, c.active_warps,
            c.max_occupancy_pct
        );
    }

    inline void print_launch_config(
        const suggestion_1D& r,
        threadTy t_per_block,
        threadTy b_per_grid,
        const input_SuggestBlockSizeResult_const_struct& in = {},
        std::size_t dynamic_smem_bytes = 0,
        std::string_view kernel_name = "",
        std::FILE* out = stdout
    ) {
        print_launch_config(r.common, t_per_block, b_per_grid, in, dynamic_smem_bytes, kernel_name, out);
    }

    inline void print_launch_config(
        const suggestion_2D& r,
        threadTy t_per_block,
        threadTy b_per_grid,
        const input_SuggestBlockSizeResult_const_struct& in = {},
        std::size_t dynamic_smem_bytes = 0,
        std::string_view kernel_name = "",
        std::FILE* out = stdout
    ) {
        print_launch_config(r.common, t_per_block, b_per_grid, in, dynamic_smem_bytes, kernel_name, out);
    }

    inline std::pair<threadTy, threadTy> threads_1d_per_block(
        std::size_t total_N,
        CUfunction f,
        CUdevice dev,
        bool prefer_larger_block_on_tie = false,
        bool use_grid_stride_loop = true,
        std::string_view kernel_name = "",
        bool require_power_of_two = false,
        int max_tpb_limit = 0,
        std::size_t smem_bytes_per_tx = 0
    ) {
        if (total_N == 0) {
            return std::make_pair(threadTy{ 1u, 1u, 1u }, threadTy{ 1u, 1u, 1u });
        }

        input_SuggestBlockSizeResult_const_struct in{};
        suggestion_1D s1d = detail::thread_and_block_number_1D(
            f, dev, in,
            [](int) -> std::size_t { return 0; },
            prefer_larger_block_on_tie,
            require_power_of_two,
            max_tpb_limit,
            smem_bytes_per_tx
        );

        const auto [t_x, b_x] = detail::resolve_grid_x_for_total_N(
            total_N,
            s1d.t_x,
            s1d.common.min_blocks_per_grid,
            dev,
            use_grid_stride_loop,
            require_power_of_two
        );

        if (t_x != s1d.t_x && smem_bytes_per_tx > 0) {
            s1d.common.static_smem_bytes = static_cast<int>(static_cast<std::size_t>(t_x) * smem_bytes_per_tx);
        }

        threadTy t{ t_x, 1u, 1u };
        threadTy b{ b_x, 1u, 1u };

        print_launch_config(s1d, t, b, in, 0, kernel_name);

        return std::make_pair(t, b);
    }

    inline std::pair<threadTy, threadTy> threads_xxz_per_block(
        std::size_t total_N,
        unsigned int fixed_t_z,
        CUfunction f,
        CUdevice dev,
        bool prefer_larger_block_on_tie = false,
        bool use_grid_stride_loop = true,
        std::string_view kernel_name = "",
        bool require_power_of_two = true,
        int max_tpb_limit = 0,
        std::size_t smem_bytes_per_tx = 0
    ) {
        const int hw_max_tz    = api::dev::attr::Get(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev);
        const unsigned int t_z = std::clamp(fixed_t_z, 1u, static_cast<unsigned int>(hw_max_tz));

        if (total_N == 0) {
            return std::make_pair(threadTy{ 1u, 1u, t_z }, threadTy{ 1u, 1u, 1u });
        }

        input_SuggestBlockSizeResult_const_struct in{};
        suggestion_2D s2d = detail::thread_and_block_number_2D(
            t_z, f, dev, in,
            [](int) -> std::size_t { return 0; },
            prefer_larger_block_on_tie,
            require_power_of_two,
            max_tpb_limit,
            smem_bytes_per_tx
        );

        const auto [t_x, b_x] = detail::resolve_grid_x_for_total_N(
            total_N,
            s2d.t_x,
            s2d.common.min_blocks_per_grid,
            dev,
            use_grid_stride_loop,
            require_power_of_two
        );

        if (t_x != s2d.t_x && smem_bytes_per_tx > 0) {
            s2d.common.static_smem_bytes = static_cast<int>(static_cast<std::size_t>(t_x) * smem_bytes_per_tx);
        }

        threadTy t{ t_x, 1u, s2d.t_z };
        threadTy b{ b_x, 1u, 1u };

        print_launch_config(s2d, t, b, in, 0, kernel_name);

        return std::make_pair(t, b);
    }

} // namespace api::suggested

#endif // API_SUGGESTED_THREAD_AND_BLOCK_N_H
